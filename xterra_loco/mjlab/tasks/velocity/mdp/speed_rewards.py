"""Motor and wheel penalties for high-speed locomotion."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import torch
from mjlab.actuator.pd_actuator import pd_torque
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from xterra_loco.mjlab.actuator.measured_leg import MEASURED_LEG_PLATEAU, MeasuredLegActuator

from .rewards import _wheel_contact_force_mag, speed_gate

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


# Match the wheel order of the DHAV-1W wheels_ground_contact sensor.
_LEG_ORDER = ("FL", "FR", "RL", "RR")
MOR_PARAMS = {
    "asset_cfg": SceneEntityCfg(
        "robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
    ),
}
RIM_MATCH_PARAMS = {
    "sensor_name": "wheels_ground_contact",
    "site_cfg": SceneEntityCfg(
        "robot", site_names=tuple(f"{leg}_axle" for leg in _LEG_ORDER), preserve_order=True
    ),
    "wheel_cfg": SceneEntityCfg(
        "robot", joint_names=tuple(f"{leg}_wheel_joint" for leg in _LEG_ORDER), preserve_order=True
    ),
    "command_name": "twist_target",
    "v0": 3.0,
    "v1": 3.5,
    "wheel_radius": 0.086,
    "max_mismatch": 2.0,
}


def motor_operating_region(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Sum squared excess above the live leg limits, capped at one per joint.

    Rebuild the derated PD request from the current entity targets and feedback.
    Compare it with the output of the same control law used by the actuator.
    Normalize by the active law's joint-side stall torque.
    """
    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos
    selected = torch.zeros(joint_pos.shape[1], dtype=torch.bool, device=joint_pos.device)
    selected[asset_cfg.joint_ids] = True
    total = joint_pos.new_zeros(env.num_envs)
    for actuator in asset.actuators:
        if not isinstance(actuator, MeasuredLegActuator):
            continue

        cmd = actuator.get_command(asset.data)
        params = {name: getattr(actuator, name) for name in actuator.param_names}
        margin = params["derate_margin"]
        near_limit = (cmd.pos < params["pos_lo"] + margin) | (cmd.pos > params["pos_hi"] - margin)
        kp = params["stiffness"] * torch.where(near_limit, params["derate_kp"], 1.0)
        request = pd_torque(kp, params["damping"], cmd)
        clipped = actuator.control_law(params, cmd)

        saturation = params["saturation_effort"]
        measured_stall = (MEASURED_LEG_PLATEAU + params["drive_offset"]).clamp_min(0.0)
        measured_stall = params["gear"] * (saturation / params["sat_nominal"]) * measured_stall
        stall = torch.where(params["law_measured"] > 0.5, measured_stall, saturation)
        excess = (request - clipped).abs() / stall.clamp_min(torch.finfo(stall.dtype).tiny)
        cost = excess.clamp(max=1.0).square()
        total = total + (cost * selected[actuator.target_ids]).sum(dim=1)
    return total


@lru_cache(maxsize=16)
def _wheel_leg_joint_ids(
    joint_names: tuple[str, ...], wheel_names: tuple[str, ...]
) -> tuple[list[int], list[int], list[int]]:
    legs = tuple(name.removesuffix("_wheel_joint") for name in wheel_names)
    hip = [joint_names.index(f"{leg}_hip_joint") for leg in legs]
    thigh = [joint_names.index(f"{leg}_thigh_joint") for leg in legs]
    calf = [joint_names.index(f"{leg}_calf_joint") for leg in legs]
    return hip, thigh, calf


def _wheel_spin_speed(asset: Entity, wheel_cfg: SceneEntityCfg) -> torch.Tensor:
    """Signed wheel-body spin about each axle in the world frame."""
    wheel_ids = wheel_cfg.joint_ids
    joint_names = tuple(asset.joint_names)
    wheel_names = (
        joint_names[wheel_ids]
        if isinstance(wheel_ids, slice)
        else tuple(joint_names[i] for i in wheel_ids)
    )
    hip, thigh, calf = _wheel_leg_joint_ids(joint_names, wheel_names)
    hip_angle = asset.data.joint_pos[:, hip]
    base_omega = asset.data.root_link_ang_vel_b
    # Hip abduction tilts the axle in the base yz plane.
    base_spin = base_omega[:, 1:2] * hip_angle.cos() + base_omega[:, 2:3] * hip_angle.sin()
    joint_vel = asset.data.joint_vel
    return joint_vel[:, wheel_ids] + joint_vel[:, thigh] + joint_vel[:, calf] + base_spin


def touchdown_rim_match(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    command_name: str,
    v0: float = 3.0,
    v1: float = 3.5,
    wheel_radius: float = 0.086,
    max_mismatch: float = 2.0,
) -> torch.Tensor:
    """Sum forward rim-speed shortfalls on the first contact step of each wheel."""
    asset = env.scene[site_cfg.name]
    heading = asset.data.heading_w
    forward = torch.stack((heading.cos(), heading.sin()), dim=-1)
    axle_vel_w = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :2]
    axle_forward = (axle_vel_w * forward.unsqueeze(1)).sum(dim=-1)
    rim = _wheel_spin_speed(asset, wheel_cfg) * wheel_radius
    mismatch = (axle_forward - rim).clamp(min=0.0, max=max_mismatch)
    first_contact = env.scene[sensor_name].compute_first_contact(env.step_dt)
    return speed_gate(env, command_name, v0, v1) * (mismatch * first_contact).sum(dim=1)


def wheel_brake_abs_spin(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    wheel_radius: float = 0.086,
    max_slip: float = 2.0,
) -> torch.Tensor:
    """Sum contact force times braking slip along the base x axis."""
    asset = env.scene[site_cfg.name]
    axle_vel_w = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :]
    base_quat = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, axle_vel_w.shape[1], -1)
    axle_vel_b = quat_apply_inverse(base_quat, axle_vel_w)
    rim = _wheel_spin_speed(asset, wheel_cfg) * wheel_radius
    skid = (axle_vel_b[..., 0] - rim).clamp(min=0.0, max=max_slip)
    force = _wheel_contact_force_mag(env, sensor_name)
    return speed_gate(env, command_name, v0, v1) * (force * skid).sum(dim=1)
