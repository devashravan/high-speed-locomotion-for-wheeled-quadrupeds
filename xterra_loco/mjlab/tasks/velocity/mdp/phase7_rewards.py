"""Phase7 reward terms: CaT constraint probability and lateral load transfer.

``cat_constraints`` -- Constraints as Terminations (Chane-Sane et al., 2024).
    Each step gets a termination probability

        delta = s(t) * max_i p_i * clip(violation_i / scale_i, 0, 1)

    over four hard rules:

    ======================  ====================================  =====
    constraint              violation                              p_i
    ======================  ====================================  =====
    body tilt               acos(-g_z) - tilt_lim  (rad)           0.25
    roll/pitch rate         |w_xy| - angvel_lim    (rad/s)         0.15
    hip/thigh/calf contact  1 if a leg link touches the terrain    0.25
    motor operating region  torque-reserve shoulder above 0.95     0.10
    ======================  ====================================  =====

    ``s(t)`` ramps 0 -> 1 over ``ramp_steps`` env steps. The algorithm
    (:class:`xterra_loco.mjlab.rl.phase7_adaptive.AdaptivePPO`) reads ``delta``
    from ``env._xt_cat_delta`` and uses it as a soft "done" in the return:
    future reward is scaled by ``1 - delta``. The robot is NOT reset, so the
    speed exam's fall count and the terrain curriculum are unaffected. The
    term also returns ``delta``, so a small negative weight adds a direct
    penalty and the TensorBoard tag shows the violation rate.

    The tilt limit sits above the 25 deg training slopes (0.44 rad), so
    standing on a slope is not a violation.

``lateral_load_transfer`` -- from "Racing a Wheeled Quadruped: Active Load
    Transfer Mitigation" (2026). LTR = (F_left - F_right) / (F_left + F_right)
    over the four wheels' normal forces. |LTR| -> 1 means one side is unloaded,
    the start of a rollover in a fast turn or sweep. Penalised above
    ``ltr_free`` (squared), gated by speed so standing turns are not charged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .rewards import torque_reserve

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
# Interleaved wheel order FL, FR, RL, RR; left = FL, RL.
_LEFT = (0, 2)
_RIGHT = (1, 3)


def _ramp(env, ramp_steps: int) -> float:
    if ramp_steps <= 0:
        return 1.0
    return min(1.0, float(env.common_step_counter) / float(ramp_steps))


def cat_constraints(
    env: "ManagerBasedRlEnv",
    tilt_lim: float = 0.65,
    tilt_scale: float = 0.35,
    p_tilt: float = 0.25,
    angvel_lim: float = 3.0,
    angvel_scale: float = 3.0,
    p_angvel: float = 0.15,
    leg_sensor_name: str | None = "leg_terrain_contact",
    p_leg: float = 0.25,
    torque_u0: float = 0.95,
    p_torque: float = 0.10,
    cat_max: float = 0.5,
    ramp_steps: int = 24 * 500,
    asset_cfg: SceneEntityCfg = _ROBOT,
    torque_asset_cfg: SceneEntityCfg | None = None,
    speed_command: str | None = None,
    speed_v_on: float = 3.5,
    speed_v_full: float = 5.0,
    speed_scale: float = 1.0,
) -> torch.Tensor:
    """See the module docstring. ``speed_command`` (Phase7b): delta is multiplied by
    a factor going 1 -> ``speed_scale`` as that command's forward speed goes
    ``speed_v_on`` -> ``speed_v_full``, so a bounding sprint is not over-penalised."""
    asset = env.scene[asset_cfg.name]
    g = asset.data.projected_gravity_b
    tilt = torch.acos(torch.clamp(-g[:, 2], -1.0, 1.0))
    parts = [p_tilt * ((tilt - tilt_lim) / tilt_scale).clamp(0.0, 1.0)]

    w_xy = torch.linalg.norm(asset.data.root_link_ang_vel_b[:, :2], dim=-1)
    parts.append(p_angvel * ((w_xy - angvel_lim) / angvel_scale).clamp(0.0, 1.0))

    if leg_sensor_name and p_leg > 0.0:
        try:
            found = env.scene[leg_sensor_name].data.found
        except KeyError:
            found = None
        if found is not None:
            hit = found.reshape(found.shape[0], -1).any(dim=-1).float()
            parts.append(p_leg * hit)

    if p_torque > 0.0 and torque_asset_cfg is not None:
        shoulder = torque_reserve(env, u0=torque_u0, asset_cfg=torque_asset_cfg)
        parts.append(p_torque * shoulder.clamp(0.0, 1.0))

    delta = torch.stack(parts, dim=-1).max(dim=-1).values
    if speed_command is not None and speed_scale != 1.0:
        v = env.command_manager.get_command(speed_command)[:, 0]
        g = ((v - speed_v_on) / max(speed_v_full - speed_v_on, 1e-6)).clamp(0.0, 1.0)
        delta = delta * (1.0 + (speed_scale - 1.0) * g)
    delta = (delta * _ramp(env, ramp_steps)).clamp(0.0, cat_max)
    delta = torch.nan_to_num(delta, nan=0.0)
    env._xt_cat_delta = delta.detach()
    return delta


def lateral_load_transfer(
    env: "ManagerBasedRlEnv",
    command_name: str,
    sensor_name: str = "wheels_ground_contact",
    ltr_free: float = 0.6,
    v_on: float = 1.0,
    v_full: float = 3.0,
) -> torch.Tensor:
    f = env.scene[sensor_name].data.force
    if f is None:
        return torch.zeros(env.num_envs, device=env.device)
    fz = f.reshape(f.shape[0], -1, 3)[:, :4, 2].abs()
    left = fz[:, list(_LEFT)].sum(dim=-1)
    right = fz[:, list(_RIGHT)].sum(dim=-1)
    total = left + right
    ltr = torch.where(total > 1.0, (left - right) / (total + 1e-6), torch.zeros_like(total))
    excess = (ltr.abs() - ltr_free).clamp(min=0.0) / (1.0 - ltr_free)
    v = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=-1)
    gate = ((v - v_on) / max(v_full - v_on, 1e-6)).clamp(0.0, 1.0)
    return excess.square() * gate
