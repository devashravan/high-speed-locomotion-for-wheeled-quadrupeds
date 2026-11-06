"""Log-only gait / propulsion metrics for the leg-propulsion study (mjlab ``MetricsTermCfg`` funcs).

Nothing here is a reward. Each function returns one value per env per step;
mjlab logs the per-episode mean under ``Episode_Metrics/<name>``.

High-speed subset: pass ``v_min`` (e.g. 2.8) and the value is zeroed on steps
whose FORWARD command ``cmd_x`` is below it. Because ``Episode_Metrics`` is a
per-step mean, a gated metric is diluted by the steps where the gate is off;
log ``hs_command`` (the gate itself) next to it and read
``metric_hs / hs_command`` as the mean over high-speed steps.

Conventions (all per wheel i in LEG_ORDER = FL, FR, RL, RR):

* Contact force ``F_i``: the ``wheels_ground_contact`` net force (world frame),
  multiplied by ``FORCE_ON_ROBOT_SIGN`` so it is the force the GROUND exerts ON
  the robot (``F_z > 0`` when standing). "Forward" is the robot heading
  ``h = (cos yaw, sin yaw, 0)``; ``F_fwd,i = F_i . h``.
* Loaded wheel: in contact (``found``) AND ``F_z,i > load_threshold`` [N]; a
  light touch or a face contact is not stance.
* Joint power: ``P_j = tau_j * qdot_j`` with ``tau = qfrc_actuator`` (joint
  space, gear included) and ``qdot = joint_vel``; positive = the actuator does
  work on the joint. Leg i's power is the sum over its hip, thigh and calf.
* Wheel surface speed: ``|omega_i| * R`` (forward commands only, so the
  wheels roll forward; the absolute value avoids the per-side joint sign).

Metrics
-------
contact_thrust      sum_i F_fwd,i over loaded wheels; ``part`` = "pos"
                    (sum of max(F,0), propulsive), "neg" (sum of min(F,0),
                    braking) or "net" (signed sum)            [N]
wheel_power         sum over wheels of tau*qdot (signed)       [W]
leg_power_loaded    sum over legs whose wheel is loaded of max(P,0) ("pos") or
                    min(P,0) ("neg")                           [W]
leg_power_unloaded  same for legs whose wheel is NOT loaded (swing / touch)
body_minus_wheel    v_body,fwd - mean over loaded wheels of |omega| R [m/s];
                    0 when no wheel is loaded. Approximate: wheel slip makes
                    it negative, a locked skidding wheel makes it positive.
leg_stroke_loaded   F_z-weighted mean over loaded wheels of
                    clip(-(v_axle - v_base) . h, 0, max_rate)  [m/s]
                    (axle moving backward relative to the base under load)
trot_pattern        1 when FL==RR, FR==RL and FL!=FR (one diagonal pair down)
diag_agree          0.5 * (1[FL==RR] + 1[FR==RL])
contact_frac        mean over wheels of the in-contact indicator (duty proxy)
touchdowns          number of wheels touching down this step
swing_time_td       sum over wheels touching down of their last air time [s]
                    (mean swing duration = swing_time_td / touchdowns)
hs_command          1 while cmd_x >= v_min (the gate)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

LEG_ORDER = ("FL", "FR", "RL", "RR")
WHEEL_RADIUS = 0.086  # DHAV1W_WHEEL_RADIUS
# The wheels_ground_contact sensor (primary = wheel, secondary = terrain,
# reduce="netforce") reports the force the WHEEL exerts on the TERRAIN: in the
# smoke test (model_1200, 64 envs, first 40 steps) every in-contact wheel had
# F_z < 0 (mean -74 N, i.e. ~ -m g / 4). Flip it to get the force on the robot.
FORCE_ON_ROBOT_SIGN = -1.0
_IDX_ATTR = "_xt_gait_joint_ids"


def _gate(env, command_name: str, v_min: float | None) -> torch.Tensor | None:
    if v_min is None:
        return None
    return (env.command_manager.get_command(command_name)[:, 0] >= v_min).float()


def _apply(value: torch.Tensor, gate: torch.Tensor | None) -> torch.Tensor:
    return value if gate is None else value * gate


def _joint_ids(env, asset_name: str) -> tuple[list[list[int]], list[int]]:
    """Per-leg (hip, thigh, calf) joint indices and the wheel joint indices, cached."""
    cache = getattr(env, _IDX_ATTR, None)
    if cache is not None:
        return cache
    names = list(env.scene[asset_name].joint_names)
    legs = [[names.index(f"{leg}_{j}_joint") for j in ("hip", "thigh", "calf")] for leg in LEG_ORDER]
    wheels = [names.index(f"{leg}_wheel_joint") for leg in LEG_ORDER]
    setattr(env, _IDX_ATTR, (legs, wheels))
    return legs, wheels


def _heading(env, asset_name: str) -> torch.Tensor:
    yaw = env.scene[asset_name].data.heading_w
    return torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)  # [B, 2]


def _forces(env, sensor_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(force on robot [B, 4, 3] world, in-contact [B, 4] bool)."""
    data = env.scene[sensor_name].data
    return FORCE_ON_ROBOT_SIGN * data.force, data.found > 0


def _loaded(force: torch.Tensor, found: torch.Tensor, load_threshold: float) -> torch.Tensor:
    return found & (force[..., 2] > load_threshold)


def hs_command(env: "ManagerBasedRlEnv", command_name: str = "twist", v_min: float = 2.8) -> torch.Tensor:
    return _gate(env, command_name, v_min)


def contact_thrust(
    env: "ManagerBasedRlEnv",
    part: str = "net",
    sensor_name: str = "wheels_ground_contact",
    asset_name: str = "robot",
    load_threshold: float = 20.0,
    command_name: str = "twist",
    v_min: float | None = None,
) -> torch.Tensor:
    force, found = _forces(env, sensor_name)
    loaded = _loaded(force, found, load_threshold).float()
    f_fwd = torch.sum(force[..., :2] * _heading(env, asset_name).unsqueeze(1), dim=-1) * loaded
    if part == "pos":
        value = f_fwd.clamp(min=0.0).sum(dim=1)
    elif part == "neg":
        value = f_fwd.clamp(max=0.0).sum(dim=1)
    elif part == "net":
        value = f_fwd.sum(dim=1)
    else:
        raise ValueError(f"contact_thrust: part must be 'pos', 'neg' or 'net', got {part!r}")
    return _apply(value, _gate(env, command_name, v_min))


def wheel_power(
    env: "ManagerBasedRlEnv",
    asset_name: str = "robot",
    command_name: str = "twist",
    v_min: float | None = None,
) -> torch.Tensor:
    data = env.scene[asset_name].data
    _, wheels = _joint_ids(env, asset_name)
    value = torch.sum(data.qfrc_actuator[:, wheels] * data.joint_vel[:, wheels], dim=1)
    return _apply(value, _gate(env, command_name, v_min))


def _leg_power(env, asset_name: str) -> torch.Tensor:
    """[B, 4] mechanical power of each leg (hip + thigh + calf)."""
    data = env.scene[asset_name].data
    legs, _ = _joint_ids(env, asset_name)
    p = data.qfrc_actuator * data.joint_vel
    return torch.stack([p[:, ids].sum(dim=1) for ids in legs], dim=1)


def _leg_power_where(env, mask_loaded: bool, part, sensor_name, asset_name, load_threshold,
                     command_name, v_min) -> torch.Tensor:
    force, found = _forces(env, sensor_name)
    loaded = _loaded(force, found, load_threshold)
    mask = (loaded if mask_loaded else ~loaded).float()
    p = _leg_power(env, asset_name)
    if part == "pos":
        value = (p.clamp(min=0.0) * mask).sum(dim=1)
    elif part == "neg":
        value = (p.clamp(max=0.0) * mask).sum(dim=1)
    else:
        raise ValueError(f"leg power: part must be 'pos' or 'neg', got {part!r}")
    return _apply(value, _gate(env, command_name, v_min))


def leg_power_loaded(
    env: "ManagerBasedRlEnv",
    part: str = "pos",
    sensor_name: str = "wheels_ground_contact",
    asset_name: str = "robot",
    load_threshold: float = 20.0,
    command_name: str = "twist",
    v_min: float | None = None,
) -> torch.Tensor:
    return _leg_power_where(env, True, part, sensor_name, asset_name, load_threshold, command_name, v_min)


def leg_power_unloaded(
    env: "ManagerBasedRlEnv",
    part: str = "pos",
    sensor_name: str = "wheels_ground_contact",
    asset_name: str = "robot",
    load_threshold: float = 20.0,
    command_name: str = "twist",
    v_min: float | None = None,
) -> torch.Tensor:
    return _leg_power_where(env, False, part, sensor_name, asset_name, load_threshold, command_name, v_min)


def body_minus_wheel(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    asset_name: str = "robot",
    load_threshold: float = 20.0,
    command_name: str = "twist",
    v_min: float | None = None,
) -> torch.Tensor:
    force, found = _forces(env, sensor_name)
    loaded = _loaded(force, found, load_threshold).float()
    data = env.scene[asset_name].data
    _, wheels = _joint_ids(env, asset_name)
    surf = data.joint_vel[:, wheels].abs() * WHEEL_RADIUS
    n = loaded.sum(dim=1)
    mean_surf = (surf * loaded).sum(dim=1) / n.clamp(min=1.0)
    v_fwd = torch.sum(data.root_link_lin_vel_w[:, :2] * _heading(env, asset_name), dim=-1)
    value = torch.where(n > 0, v_fwd - mean_surf, torch.zeros_like(v_fwd))
    return _apply(value, _gate(env, command_name, v_min))


def leg_stroke_loaded(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    asset_name: str = "robot",
    axle_site_names: tuple[str, ...] = tuple(f"{leg}_axle" for leg in LEG_ORDER),
    load_threshold: float = 20.0,
    max_rate: float = 3.0,
    command_name: str = "twist",
    v_min: float | None = None,
) -> torch.Tensor:
    force, found = _forces(env, sensor_name)
    w = _loaded(force, found, load_threshold).float() * force[..., 2].clamp(min=0.0)
    asset = env.scene[asset_name]
    ids = getattr(env, "_xt_gait_axle_ids", None)
    if ids is None:
        names = list(asset.site_names)
        ids = [names.index(s) for s in axle_site_names]
        env._xt_gait_axle_ids = ids
    rel = asset.data.site_lin_vel_w[:, ids, :2] - asset.data.root_link_lin_vel_w[:, None, :2]
    rel_fwd = torch.sum(rel * _heading(env, asset_name).unsqueeze(1), dim=-1)  # [B, 4]
    stroke = (-rel_fwd).clamp(min=0.0, max=max_rate)
    value = (w * stroke).sum(dim=1) / w.sum(dim=1).clamp(min=1e-6)
    return _apply(value, _gate(env, command_name, v_min))


def _contact_states(env, sensor_name: str) -> torch.Tensor:
    return env.scene[sensor_name].data.found > 0  # [B, 4] FL, FR, RL, RR


def trot_pattern(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    command_name: str = "twist",
    v_min: float | None = None,
) -> torch.Tensor:
    c = _contact_states(env, sensor_name)
    value = ((c[:, 0] == c[:, 3]) & (c[:, 1] == c[:, 2]) & (c[:, 0] != c[:, 1])).float()
    return _apply(value, _gate(env, command_name, v_min))


def diag_agree(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    command_name: str = "twist",
    v_min: float | None = None,
) -> torch.Tensor:
    c = _contact_states(env, sensor_name)
    value = 0.5 * ((c[:, 0] == c[:, 3]).float() + (c[:, 1] == c[:, 2]).float())
    return _apply(value, _gate(env, command_name, v_min))


def contact_frac(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    command_name: str = "twist",
    v_min: float | None = None,
) -> torch.Tensor:
    value = _contact_states(env, sensor_name).float().mean(dim=1)
    return _apply(value, _gate(env, command_name, v_min))


def touchdowns(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    command_name: str = "twist",
    v_min: float | None = None,
) -> torch.Tensor:
    first = env.scene[sensor_name].compute_first_contact(env.step_dt).float()
    return _apply(first.sum(dim=1), _gate(env, command_name, v_min))


def swing_time_td(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    command_name: str = "twist",
    v_min: float | None = None,
) -> torch.Tensor:
    sensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt).float()
    value = (first * sensor.data.last_air_time).sum(dim=1)
    return _apply(value, _gate(env, command_name, v_min))
