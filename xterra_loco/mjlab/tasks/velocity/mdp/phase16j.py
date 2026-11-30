"""Phase16j terms (see ``docs/phase16j.md``).

* ``prerun_level16j``: p16i_1000 stands ~10 deg nose-down before the run (front legs folded: thigh
  0.45, calf -1.68 against the default 0.65 / -1.44; seen in the training sim and in MuJoCo), then
  snaps level when it launches. Before the run (zero command: no launch yet, or the launch lane's
  hold) and for ``launch_s`` after the launch, pitch and roll beyond ``free_deg`` cost
  ((angle - free) / scale)^2, clamped. Pitch counts both ways (nose-down and rearing).
* ``turn_lift16j``: while turning (|wz| command >= ``wz_on``, |vx| <= ``vx_max``) each wheel in the air
  is paid for its height above the lowest wheel, up to ``h_target`` (a dog / horse step instead of
  a shuffle), averaged over the four wheels.
* ``ride_cap16j``: p16i_1000 rides 47-49 cm while running (stands 42.4; member A all_obj runs 43.7),
  in the training sim and in MuJoCo. Running (|vx| command ramping in over 1.5 -> 2.5 m/s) on smooth
  tiles, trunk height above ``h_max`` costs ((h - h_max) / ``scale``)^2, clamped. The lower side
  stays 16g's stance band (>= 0.43 - 0.015 m), so the target window is ~0.415-0.45 m: room for the
  stride, no crouch.
* ``run_bounce16j``: running, the trunk's vertical speed squared (/ ``vz_scale``): less bounce, less
  energy lost per stride (COT).
* ``turn_smooth16j``: in the same turns, the leg targets' second difference (jerk of the stepping
  pattern) squared, so the stepping is smooth.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from .phase16b import nose_down_rad
from .phase16i import _leg_targets

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _since_launch(env, command_name: str) -> torch.Tensor:
    term = env.command_manager.get_term(command_name)
    if hasattr(term, "since_launch"):
        return term.since_launch()
    return torch.full((env.num_envs,), 1e3, device=env.device)


def prerun_level16j(env: "ManagerBasedRlEnv", command_name: str = "twist", free_deg: float = 1.0,
                    scale_deg: float = 3.0, launch_s: float = 1.0, cmd_zero: float = 0.05,
                    clamp: float = 25.0) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    t = _since_launch(env, command_name)
    pre = (cmd[:, :3].abs().amax(dim=1) < float(cmd_zero)) & ((t >= 999.0) | (t < 0.0))
    launch = (t >= 0.0) & (t < float(launch_s))
    p = nose_down_rad(env)
    g = env.scene["robot"].data.projected_gravity_b
    r = torch.asin((-g[:, 1]).clamp(-1.0, 1.0))
    free, sc = math.radians(free_deg), math.radians(scale_deg)
    pen = ((p.abs() - free).clamp(min=0.0) / sc).square() + ((r.abs() - free).clamp(min=0.0) / sc).square()
    return torch.nan_to_num(pen.clamp(max=float(clamp)) * (pre | launch).float(), nan=0.0)


def _turn_gate(env, command_name: str, wz_on: float, wz_full: float, vx_max: float) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    g = ((cmd[:, 2].abs() - wz_on) / max(wz_full - wz_on, 1e-6)).clamp(0.0, 1.0)
    return g * (cmd[:, 0].abs() <= vx_max).float()


def turn_lift16j(env: "ManagerBasedRlEnv", sensor_name: str = "wheels_ground_contact",
                 wheel_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=(".*_wheel",)),
                 command_name: str = "twist_target", wz_on: float = 0.3, wz_full: float = 0.8,
                 vx_max: float = 2.0, h_target: float = 0.06) -> torch.Tensor:
    z = env.scene[wheel_cfg.name].data.body_link_pos_w[:, wheel_cfg.body_ids, 2]
    lift = (z - z.min(dim=1, keepdim=True).values).clamp(min=0.0, max=float(h_target)) / float(h_target)
    air = env.scene[sensor_name].data.current_air_time[:, :4] > 0.0
    paid = (lift * air.float()).mean(dim=1)
    return torch.nan_to_num(paid * _turn_gate(env, command_name, wz_on, wz_full, vx_max), nan=0.0)


def turn_smooth16j(env: "ManagerBasedRlEnv", command_name: str = "twist_target", wz_on: float = 0.3,
                   wz_full: float = 0.8, vx_max: float = 2.0, scale: float = 0.05) -> torch.Tensor:
    q = _leg_targets(env)
    p1 = getattr(env, "_p16j_q1", None)
    p2 = getattr(env, "_p16j_q2", None)
    if p1 is None or p1.shape != q.shape:
        p1, p2 = q.clone(), q.clone()
    fresh = (env.episode_length_buf <= 2).unsqueeze(-1)
    p1 = torch.where(fresh, q, p1)
    p2 = torch.where(fresh, q, p2)
    jerk = ((q - 2.0 * p1 + p2) / float(scale)).square().mean(dim=1).clamp(max=50.0)
    env._p16j_q2, env._p16j_q1 = p1.detach().clone(), q.detach().clone()
    return torch.nan_to_num(jerk * _turn_gate(env, command_name, wz_on, wz_full, vx_max), nan=0.0)


def _run_gate(env, command_name: str, v_on: float, v_full: float) -> torch.Tensor:
    vx = env.command_manager.get_command(command_name)[:, 0].abs()
    return ((vx - v_on) / max(v_full - v_on, 1e-6)).clamp(0.0, 1.0)


def _upright(env) -> torch.Tensor:
    return (-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7


def ride_cap16j(env: "ManagerBasedRlEnv", height_sensor_name: str = "base_clearance",
                command_name: str = "twist_target", h_max: float = 0.45, scale: float = 0.02,
                v_on: float = 1.5, v_full: float = 2.5, smooth_only: bool = True) -> torch.Tensor:
    h = env.scene[height_sensor_name].data.heights.mean(dim=1)
    pen = ((h - float(h_max)).clamp(min=0.0) / float(scale)).square().clamp(max=25.0)
    gate = _run_gate(env, command_name, v_on, v_full) * _upright(env)
    if smooth_only:
        try:
            from .phase16f import ROUGH_16F
            from .phase16g import rough_mask
            gate = gate * (~rough_mask(env, ROUGH_16F)).float()
        except Exception:  # noqa: BLE001 -- no terrain levels (unit tests): every tile counts
            pass
    return torch.nan_to_num(pen * gate, nan=0.0)


def run_bounce16j(env: "ManagerBasedRlEnv", command_name: str = "twist_target", vz_scale: float = 0.2,
                  v_on: float = 1.5, v_full: float = 2.5) -> torch.Tensor:
    vz = env.scene["robot"].data.root_link_lin_vel_w[:, 2]
    pen = (vz / float(vz_scale)).square().clamp(max=25.0)
    return torch.nan_to_num(pen * _run_gate(env, command_name, v_on, v_full) * _upright(env), nan=0.0)


__all__ = ["prerun_level16j", "turn_lift16j", "turn_smooth16j", "ride_cap16j", "run_bounce16j"]
