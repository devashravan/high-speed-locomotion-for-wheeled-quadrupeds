"""Phase16c terms: walk with the legs at low speed (``docs/phase16c.md``, ``rl/phase16c_model.py``).

The policy caps its own wheel targets by the commanded speed (3 rad/s up to 2 m/s, rising to
38 rad/s at 3.5 m/s), blended in over ``ramp_iters`` iterations. These terms use the same schedule:

* ``wheel_walk_excess``: the MEASURED wheel speed above that cap (+ a margin) is priced, so the
  robot cannot coast on freely rolling wheels; it must carry itself on its legs.
* ``gait_imitation16c``: Phase16b's trot reference with the wheel share taken from the cap, so at
  1-2 m/s the reference is a real walking stride (0.2-0.36 m), not an 8 cm shuffle.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from .phase12 import p12_iter
from .phase16b import WHEEL_RADIUS, hybrid_reference, motion_gate

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

WALK_WHEEL, WALK_V0, WALK_V1, WHEEL_MAX = 3.0, 2.0, 3.5, 38.0     # rad/s, m/s, m/s, rad/s
WALK_RAMP_ITERS = 800


def walk_mix(env, ramp_iters: float = WALK_RAMP_ITERS) -> float:
    """0 -> 1 over the first ``ramp_iters`` iterations (WalkPPO's walk_mix, one step per update)."""
    return min(1.0, max(0.0, p12_iter(env) / max(float(ramp_iters), 1.0)))


def walk_cap_env(env, vx_abs: torch.Tensor, ramp_iters: float = WALK_RAMP_ITERS, w_walk: float = WALK_WHEEL,
                 v0: float = WALK_V0, v1: float = WALK_V1, w_max: float = WHEEL_MAX) -> torch.Tensor:
    r = ((vx_abs - v0) / max(v1 - v0, 1e-6)).clamp(0.0, 1.0)
    c = w_walk + (w_max - w_walk) * r
    return w_max + walk_mix(env, ramp_iters) * (c - w_max)


def wheel_walk_excess(env: "ManagerBasedRlEnv", wheel_cfg: SceneEntityCfg, command_name: str = "twist",
                      margin: float = 2.0, scale: float = 4.0, ramp_iters: float = WALK_RAMP_ITERS) -> torch.Tensor:
    """sum over wheels of ((|omega| - cap(|vx cmd|) - margin) / scale)^2: the wheels may not spin
    (driven or coasting) faster than the walking cap the policy itself uses."""
    vx = env.command_manager.get_command(command_name)[:, 0].abs()
    cap = walk_cap_env(env, vx, ramp_iters).unsqueeze(-1)
    w = env.scene[wheel_cfg.name].data.joint_vel[:, wheel_cfg.joint_ids].abs()
    return ((w - cap - margin).clamp(min=0.0) / scale).square().sum(dim=1)


def gait_imitation16c(env: "ManagerBasedRlEnv", ref_command: str = "twist_ref", clock_command: str = "twist",
                      motion_command: str = "twist_target", v_on: float = 0.3, v_full: float = 0.6,
                      yaw_k: float = 1.0, stride_min: float = 0.08, lift_min: float = 0.05, v_step: float = 1.0,
                      v_off0: float = 5.5, v_off1: float = 7.0, k_pos: float = 2.0, k_vel: float = 0.01,
                      w_vel: float = 0.3, ramp_iters: float = WALK_RAMP_ITERS) -> torch.Tensor:
    """Phase16b's ``gait_imitation16b`` with the reference's wheel share = the walking cap x R."""
    term = env.command_manager.get_term(clock_command)
    v = env.command_manager.get_command(ref_command)[:, 0]
    v_wheel = walk_cap_env(env, v.abs(), ramp_iters) * WHEEL_RADIUS
    f = term.gait_freq(term.command[:, 0])
    dt = float(env.step_dt)
    q_ref = hybrid_reference(term, v, term.gait_phase, f, stride_min, lift_min, v_step, v_wheel)
    q_nxt = hybrid_reference(term, v, term.gait_phase + 2.0 * math.pi * f * dt, f, stride_min, lift_min,
                             v_step, v_wheel)
    qd_ref = (q_nxt - q_ref) / dt
    q, qd = term.leg_state()
    e_pos = (q_ref - q).square().sum(dim=(-1, -2))
    e_vel = (qd_ref - qd).square().sum(dim=(-1, -2))
    r = (1.0 - w_vel) * torch.exp(-k_pos * e_pos) + w_vel * torch.exp(-k_vel * e_vel)
    fade = 1.0 - ((v.abs() - v_off0) / max(v_off1 - v_off0, 1e-6)).clamp(0.0, 1.0)
    return r * fade * motion_gate(env, motion_command, v_on, v_full, yaw_k)
