"""Phase16e terms (``docs/phase16e.md``): p16d_1600 continued, aimed at its remaining failures.

p16d_1600 fails 4 of the 98 non-stacked sweep runs: blocks seeds 0 / 1, mixed seed 2 (all after
its trunk hits a 10 cm block at ~4 m/s) and the 30 ms latency dash (self-collision). Measured:

* the blocks tile's speed limit sat at its 0.8 m/s floor for all of Phase16c and 16d (the exam
  saw 22-37 % falls, half of them with a payload), so blocks were never trained above ~1.7 m/s;
  the sweep runs them at ~4 m/s;
* the reference swing lift is 5-6 cm at speed, under the 10 cm blocks; the trunk touched a
  block within 2-5 s in all three blocks runs (passing seed included);
* leg joints at 1.28-1.44x their rated speed on rough ground (1.02x on flat), 1.43x in the
  30 ms latency run where the front calf touched its hip.

Terms here:

* ``speed_cells16e``: Phase11's per-tile speed exam with per-tile FLOORS (blocks >= 3 m/s), so the
  blocks tile is trained at the speed it is scored at whatever the exam says.
* ``lifted_reference`` / ``gait_imitation16e`` / ``knee_imitation16e``: Phase16d's gait terms with
  a terrain-aware swing lift: 11 cm on the tiles with 10 cm features from 1-2 m/s (6 cm elsewhere).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .phase8 import leg_ik, reference_foot
from .phase11 import speed_cells11
from .phase16b import WHEEL_RADIUS, motion_gate
from .phase16d import walk_cap16d

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

ROUGH_16E = ("blocks", "steps", "curbs", "obstacles", "ridges", "rubble")


# ------------------------------------------------------------------ speed exam with floors
def _apply_floors(env, names, floors: dict) -> bool:
    caps = getattr(env, "_xt_speed_grid", None)
    if caps is None or len(caps) != len(names):
        return False
    changed = False
    for i, nm in enumerate(names):
        f = floors.get(nm)
        if f is not None and caps[i] < float(f):
            caps[i] = round(float(f), 3)
            changed = True
    return changed


def speed_cells16e(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, floor_by_terrain: dict | None = None,
                   **kwargs) -> dict[str, torch.Tensor]:
    """``speed_cells11`` whose per-tile limit never drops below ``floor_by_terrain[name]``.

    The floors are applied before the exam (so a warm start's 0.8 m/s blocks limit is lifted at
    once) and after it (a demotion stops at the floor); the command term gets the floored grid."""
    floors = floor_by_terrain or {}
    names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains.keys())
    _apply_floors(env, names, floors)
    out = speed_cells11(env, env_ids, **kwargs)
    if _apply_floors(env, names, floors):
        caps = env._xt_speed_grid
        term = env.command_manager.get_term(kwargs.get("command_name", "twist"))
        grid = torch.tensor(caps, dtype=torch.float32).view(len(caps), 1)
        fleet = float(grid.max())
        env._xt_speed_cap_x = fleet
        x_rev = float(kwargs.get("x_reverse", 1.0))
        term.cfg.ranges.lin_vel_x = (-min(x_rev, fleet), fleet)
        term.set_cap_grid(grid)
        st = getattr(env, "_p11_exam", None)
        if st is not None:
            st["pushed"] = list(caps)
            st["out"] = None
        for i, nm in enumerate(names):
            out[f"cap/{nm}"] = caps[i]
        out["fleet_cap"] = fleet
    return out


# ------------------------------------------------------------------ terrain-aware swing lift
def rough_mask(env, rough: tuple = ROUGH_16E) -> torch.Tensor:
    """[N] bool: the robot spawned on one of the ``rough`` tiles (``terrain.terrain_types``)."""
    terrain = getattr(env.scene, "terrain", None)
    types = getattr(terrain, "terrain_types", None) if terrain is not None else None
    if types is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    table = torch.tensor([n in rough for n in names], dtype=torch.bool, device=env.device)
    return table[types.long().clamp(0, len(names) - 1)]


def lifted_reference(term, v_ref: torch.Tensor, phase: torch.Tensor, f: torch.Tensor, stride_min: float,
                     lift: torch.Tensor, v_step: float, v_wheel: torch.Tensor) -> torch.Tensor:
    """Phase16b's ``hybrid_reference`` with a per-env minimum swing lift ``lift`` [N] (m)."""
    g = term._legs()
    cfg = term.cfg
    va = v_ref.abs()
    push = (va - v_wheel).clamp(min=0.0)
    L_push = (push * float(cfg.duty) / f).clamp(max=float(cfg.stride_max))
    L_min = stride_min * (va / max(v_step, 1e-6)).clamp(max=1.0)
    L = torch.maximum(L_push, L_min) * torch.sign(v_ref + 1e-6)
    lz = torch.maximum(float(cfg.swing_lift) * (L_push / 0.08).clamp(max=1.0), lift)
    L, lz = L.unsqueeze(-1), lz.unsqueeze(-1)
    s = phase.unsqueeze(-1) / (2.0 * math.pi) + g["offsets"]
    dx, dz = reference_foot(s, L, lz, float(cfg.duty))
    centre = g["x0"] * (1.0 - (L.abs() / float(cfg.stride_max)).clamp(max=1.0))
    thigh, calf = leg_ik(centre + dx, g["z0"] + dz)
    hip = g["hip0"].expand_as(thigh)
    return torch.stack((hip, thigh, calf), dim=-1)


def _lift(env, v: torch.Tensor, lift_min: float, lift_rough: float, v0: float, v1: float) -> torch.Tensor:
    ramp = ((v.abs() - v0) / max(v1 - v0, 1e-6)).clamp(0.0, 1.0)
    rough = rough_mask(env).float()
    return lift_min + (lift_rough - lift_min) * ramp * rough


def _reference16e(env, ref_command, clock_command, stride_min, lift_min, lift_rough, lift_v0, lift_v1, v_step):
    term = env.command_manager.get_term(clock_command)
    v = env.command_manager.get_command(ref_command)[:, 0]
    v_wheel = walk_cap16d(v) * WHEEL_RADIUS
    lift = _lift(env, v, lift_min, lift_rough, lift_v0, lift_v1)
    f = term.gait_freq(term.command[:, 0])
    dt = float(env.step_dt)
    q_ref = lifted_reference(term, v, term.gait_phase, f, stride_min, lift, v_step, v_wheel)
    q_nxt = lifted_reference(term, v, term.gait_phase + 2.0 * math.pi * f * dt, f, stride_min, lift, v_step, v_wheel)
    q, qd = term.leg_state()
    return v, q_ref, (q_nxt - q_ref) / dt, q, qd


def gait_imitation16e(env: "ManagerBasedRlEnv", ref_command: str = "twist_ref", clock_command: str = "twist",
                      motion_command: str = "twist_target", v_on: float = 0.3, v_full: float = 0.6,
                      yaw_k: float = 1.0, stride_min: float = 0.08, lift_min: float = 0.06,
                      lift_rough: float = 0.11, lift_v0: float = 1.0, lift_v1: float = 2.0, v_step: float = 1.0,
                      v_off0: float = 6.5, v_off1: float = 7.5, k_pos: float = 2.0, k_vel: float = 0.01,
                      w_vel: float = 0.3) -> torch.Tensor:
    """Phase16d's gait imitation with the rough-tile swing lift."""
    v, q_ref, qd_ref, q, qd = _reference16e(env, ref_command, clock_command, stride_min, lift_min, lift_rough,
                                            lift_v0, lift_v1, v_step)
    e_pos = (q_ref - q).square().sum(dim=(-1, -2))
    e_vel = (qd_ref - qd).square().sum(dim=(-1, -2))
    r = (1.0 - w_vel) * torch.exp(-k_pos * e_pos) + w_vel * torch.exp(-k_vel * e_vel)
    fade = 1.0 - ((v.abs() - v_off0) / max(v_off1 - v_off0, 1e-6)).clamp(0.0, 1.0)
    return r * fade * motion_gate(env, motion_command, v_on, v_full, yaw_k)


def knee_imitation16e(env: "ManagerBasedRlEnv", ref_command: str = "twist_ref", clock_command: str = "twist",
                      motion_command: str = "twist_target", v_on: float = 0.3, v_full: float = 0.6,
                      yaw_k: float = 1.0, stride_min: float = 0.08, lift_min: float = 0.06,
                      lift_rough: float = 0.11, lift_v0: float = 1.0, lift_v1: float = 2.0, v_step: float = 1.0,
                      k_pos: float = 8.0, k_vel: float = 0.04, w_vel: float = 0.3) -> torch.Tensor:
    """Phase16d's calf-only imitation with the rough-tile swing lift (the knee folds the foot up)."""
    _, q_ref, qd_ref, q, qd = _reference16e(env, ref_command, clock_command, stride_min, lift_min, lift_rough,
                                            lift_v0, lift_v1, v_step)
    e_pos = (q_ref[..., 2] - q[..., 2]).square().sum(dim=-1)
    e_vel = (qd_ref[..., 2] - qd[..., 2]).square().sum(dim=-1)
    r = (1.0 - w_vel) * torch.exp(-k_pos * e_pos) + w_vel * torch.exp(-k_vel * e_vel)
    return r * motion_gate(env, motion_command, v_on, v_full, yaw_k)
