"""Phase16 terms: speed above 6 m/s with the deployability gate kept; continued from ``p15_1000``.

Measured on ``p15_1000`` (100 m flat dash, 9.5 m/s stick, from 8 s):
* wheels pinned at their 45 rad/s clip: rolling alone gives 3.3 m/s, and near the clip the DC
  motor has ~2 Nm of its 14 Nm left. Everything above 3.3 m/s is the leg sweeping a grounded
  wheel back under the body (p13_3500 5.85 m/s, p14_1500 5.81, p15_1000 5.28);
* legs near their limit 40 % of the time (p14_1500: 70 %): Phase15 moved the leg-drive rewards
  to 3.8 m/s and capped the front wheels at 5 cm behind the hip at EVERY instant, which cuts the
  back half of every push;
* leg exploration shrank all run (leg std 0.21 -> 0.15, entropy -1.0 -> -5.3).
* stacked failures, factor by factor on 10 cm bars: the 10 kg corner payload alone falls at
  8 m; pushes + friction + latency without it fall at 14 m; latency or friction alone pass.
  Phase15 trained the payload on 25 % of resets and bars on 6 % of tiles, almost never together.

New terms:
* ``behind_hip16`` / ``front_behind_hip16``: the instantaneous rule relaxed above 4.5 m/s (front
  axle up to 12 cm behind the hip at 5.5 m/s and up) so the stance push can finish;
* ``front_avg16``: the stride-AVERAGED front axle (EMA, ~0.4 s) must stay within 5 cm of the hip:
  wheels under the front of the body on average, as XTerra asked;
* ``touchdown_reach16``: front wheels that land ahead of their hip pay (an average over landings, paid per step; reach forward, push
  through the hip line);
* ``body_level16``: pitch / roll deadband 1 deg below 1.5 m/s, 2 deg from 2.5 m/s;
* ``cat16``: Phase15's CaT with the relaxed front rule;
* ``sweep_payload16``: payload up to 20 kg, more often on rough tiles (bars, blocks, rubble, ...);
* ``terrain_sampler16``: a sprint mix (mostly flat) blended into the full mix over iterations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from . import phase14 as p14
from . import phase15 as p15
from .phase7_rewards import _ramp, cat_constraints
from .phase12 import p12_iter, terrain_sampler12

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

FRONT_HIP_X = p15.FRONT_HIP_X
REAR_HIP_X = p15.REAR_HIP_X
_FRONT = [0, 1]
_REAR = [2, 3]


def _lerp_gate(env, command_name: str, v0: float, v1: float) -> torch.Tensor:
    vx = env.command_manager.get_command(command_name)[:, 0].abs()
    return ((vx - v0) / max(v1 - v0, 1e-6)).clamp(0.0, 1.0)


def front_allowance16(env, command_name: str, front_back: float, front_back_fast: float,
                      v0: float, v1: float) -> torch.Tensor:
    """How far [m] a grounded front axle may sit behind its hip: ``front_back`` up to ``v0`` m/s,
    ``front_back_fast`` from ``v1``. [B, 1]."""
    g = _lerp_gate(env, command_name, v0, v1)
    return (front_back + (front_back_fast - front_back) * g).unsqueeze(-1)


# ------------------------------------------------------------------ geometry
def behind_hip16(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg, sensor_name: str, command_name: str,
                 front_back: float = 0.05, front_back_fast: float = 0.12, v0: float = 4.5, v1: float = 5.5,
                 rear_back: float = 0.15, contact_force: float = 10.0) -> torch.Tensor:
    """Phase15's ``behind_hip15`` with the front allowance growing with the command (see module)."""
    x = p14.axle_pos_b(env, site_cfg)[..., 0]
    g = p15._grounded(env, sensor_name, contact_force).float()
    fb = front_allowance16(env, command_name, front_back, front_back_fast, v0, v1)
    f = ((FRONT_HIP_X - fb) - x[:, _FRONT]).clamp(min=0.0) * g[:, _FRONT]
    r = ((REAR_HIP_X - rear_back) - x[:, _REAR]).clamp(min=0.0) * g[:, _REAR]
    return f.sum(dim=1) + r.sum(dim=1)


def front_behind_hip16(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg, sensor_name: str, command_name: str,
                       front_back: float = 0.05, front_back_fast: float = 0.12, v0: float = 4.5,
                       v1: float = 5.5, contact_force: float = 10.0) -> torch.Tensor:
    """Largest distance [m] a grounded front axle sits behind ``hip - allowance`` (for the CaT)."""
    x = p14.axle_pos_b(env, site_cfg)[..., 0][:, _FRONT]
    g = p15._grounded(env, sensor_name, contact_force)[:, _FRONT].float()
    fb = front_allowance16(env, command_name, front_back, front_back_fast, v0, v1)
    return (((FRONT_HIP_X - fb) - x).clamp(min=0.0) * g).max(dim=1).values


def front_avg16(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg, sensor_name: str,
                avg_back: float = 0.05, tau_s: float = 0.4, contact_force: float = 10.0) -> torch.Tensor:
    """Summed shortfall [m] of the stride-averaged front axle x (EMA over grounded steps, time
    constant ``tau_s``) behind ``hip - avg_back``. Wheels under the front of the body ON AVERAGE:
    a push may end behind the hip if the wheel landed ahead of it."""
    x = p14.axle_pos_b(env, site_cfg)[..., 0][:, _FRONT] - FRONT_HIP_X
    g = p15._grounded(env, sensor_name, contact_force)[:, _FRONT]
    ema = getattr(env, "_p16_front_ema", None)
    if ema is None or ema.shape != x.shape:
        ema = env._p16_front_ema = torch.zeros_like(x)
    fresh = (env.episode_length_buf <= 1).unsqueeze(-1).expand_as(x)
    a = min(1.0, float(env.step_dt) / max(tau_s, 1e-6))
    new = torch.where(g, ema + a * (x - ema), ema)
    new = torch.where(fresh, torch.zeros_like(x), new)
    env._p16_front_ema = new.detach()
    return (-avg_back - new).clamp(min=0.0).sum(dim=1)


def touchdown_reach16(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg, sensor_name: str, command_name: str,
                      v0: float = 3.3, v1: float = 3.8, ahead_max: float = 0.15, alpha: float = 0.3,
                      contact_force: float = 10.0) -> torch.Tensor:
    """Where the front wheels land: per front leg an average (EMA, ``alpha`` per touchdown) of
    clamp(x_axle - x_hip, 0, ``ahead_max``) [m] at the step the wheel touches down, summed and paid
    EVERY step, gated by the command (``v0`` -> ``v1``). Paid per step, not per touchdown, so more
    touchdowns earn nothing: only landing further ahead does."""
    x = p14.axle_pos_b(env, site_cfg)[..., 0][:, _FRONT] - FRONT_HIP_X
    g = p15._grounded(env, sensor_name, contact_force)[:, _FRONT]
    prev = getattr(env, "_p16_front_ground", None)
    if prev is None or prev.shape != g.shape:
        prev = g.clone()
    ema = getattr(env, "_p16_td_ema", None)
    if ema is None or ema.shape != x.shape:
        ema = torch.zeros_like(x)
    fresh = (env.episode_length_buf <= 1).unsqueeze(-1).expand_as(x)
    land = g & ~prev & ~fresh
    ema = torch.where(land, ema + alpha * (x.clamp(0.0, ahead_max) - ema), ema)
    ema = torch.where(fresh, torch.zeros_like(ema), ema)
    env._p16_front_ground = g.clone()
    env._p16_td_ema = ema.detach()
    return ema.sum(dim=1) * _lerp_gate(env, command_name, v0, v1)


def body_level16(env: "ManagerBasedRlEnv", command_name: str = "twist", deadband_slow: float = 0.0175,
                 deadband_fast: float = 0.035, v0: float = 1.5, v1: float = 2.5) -> torch.Tensor:
    """|pitch| + |roll| [rad] beyond a deadband of 1 deg below ``v0`` m/s and 2 deg from ``v1``.
    p15_1000 rode 2-3 deg nose-down at 0-1.5 m/s."""
    gv = env.scene["robot"].data.projected_gravity_b
    pitch = torch.asin(gv[:, 0].clamp(-1.0, 1.0)).abs()
    roll = torch.asin(gv[:, 1].clamp(-1.0, 1.0)).abs()
    db = deadband_slow + (deadband_fast - deadband_slow) * _lerp_gate(env, command_name, v0, v1)
    return (pitch - db).clamp(min=0.0) + (roll - db).clamp(min=0.0)


# ------------------------------------------------------------------ constraints
def cat16(env: "ManagerBasedRlEnv", site_cfg: SceneEntityCfg, sensor_name: str, command_name: str,
          hip_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_hip_joint",)),
          hip_free: float = 0.30, hip_scale: float = 0.15, p_hip: float = 0.03,
          front_back: float = 0.05, front_back_fast: float = 0.12, v0: float = 4.5, v1: float = 5.5,
          front_free: float = 0.05, front_scale: float = 0.10, p_front: float = 0.03,
          gap_cat: float = 0.28, gap_scale: float = 0.06, p_gap: float = 0.03,
          stance_ramp_steps: int = 0, cat_max15: float = 0.06, **cat_kwargs) -> torch.Tensor:
    """Phase15's ``cat15`` (tilt / tumbling, hips, front support, leg gap) with the front rule's
    allowance growing with the command like ``behind_hip16``."""
    base = cat_constraints(env, **cat_kwargs)
    q = env.scene[hip_cfg.name].data.joint_pos[:, hip_cfg.joint_ids].abs().max(dim=1).values
    f = front_behind_hip16(env, site_cfg, sensor_name, command_name, front_back=front_back,
                           front_back_fast=front_back_fast, v0=v0, v1=v1)
    d = p15.min_lateral_gap15(env, site_cfg)
    r = _ramp(env, stance_ramp_steps)
    dh = p_hip * ((q - hip_free) / hip_scale).clamp(0.0, 1.0)
    df = p_front * ((f - front_free) / front_scale).clamp(0.0, 1.0)
    dg = p_gap * ((gap_cat - d) / gap_scale).clamp(0.0, 1.0)
    delta = torch.stack((base, r * dh, r * df, r * dg), dim=-1).max(dim=-1).values
    delta = torch.nan_to_num(delta, nan=0.0).clamp(0.0, cat_max15)
    env._xt_cat_delta = delta.detach()
    return delta


# ------------------------------------------------------------------ payload
@requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat", recompute=RecomputeLevel.set_const)
def sweep_payload16(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None, prob: float = 0.25,
                    prob_by_terrain: dict | None = None, kg_bands: tuple = ((6.0, 12.0), (12.0, 20.0)),
                    heavy_prob: float = 0.3, corner_prob: float = 0.6, xy: tuple[float, float] = (0.05, 0.07),
                    z: tuple[float, float] = (0.10, 0.14),
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",))) -> None:
    """Phase15's sweep payload (whole-robot CoM moved like the scenario script), up to 20 kg, with
    a per-terrain chance: ``prob_by_terrain[name]`` for robots spawned on that tile, else ``prob``.

    Reads ``terrain.terrain_types`` set by the spawn sampler for this reset. Robots it skips keep
    whatever ``base_inertia`` drew; robots it picks get the payload (overriding it).
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if env_ids.numel() == 0:
        return
    p = torch.full((env_ids.numel(),), float(prob), device=env_ids.device)
    terrain = getattr(env.scene, "terrain", None)
    if prob_by_terrain and terrain is not None and getattr(terrain, "terrain_types", None) is not None:
        names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
        table = torch.tensor([float(prob_by_terrain.get(n, prob)) for n in names], device=env_ids.device)
        types = terrain.terrain_types[env_ids].long().clamp(0, len(names) - 1)
        p = table[types]
    pick = env_ids[torch.rand(env_ids.numel(), device=env_ids.device) < p]
    if pick.numel() == 0:
        return
    p15.sweep_payload15(env, pick, prob=1.0, kg_bands=kg_bands, heavy_prob=heavy_prob,
                        corner_prob=corner_prob, xy=xy, z=z, asset_cfg=asset_cfg)


# ------------------------------------------------------------------ curriculum
def blend_shares(sprint: dict, full: dict, w: float) -> dict:
    """(1 - w) * sprint + w * full over the union of names, renormalized."""
    names = list(dict.fromkeys(list(full) + list(sprint)))
    s = {n: (1.0 - w) * float(sprint.get(n, 0.0)) + w * float(full.get(n, 0.0)) for n in names}
    tot = sum(s.values()) or 1.0
    return {n: v / tot for n, v in s.items()}


def terrain_sampler16(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, base_shares: dict,
                      sprint_shares: dict | None = None, sprint_until: float = 1500.0,
                      blend_until: float = 2000.0, **kwargs) -> dict[str, torch.Tensor]:
    """Phase12's spawn sampler with the type mix moving from ``sprint_shares`` (mostly flat) to
    ``base_shares`` between iterations ``sprint_until`` and ``blend_until``."""
    it = float(p12_iter(env))
    if sprint_shares:
        w = min(1.0, max(0.0, (it - sprint_until) / max(blend_until - sprint_until, 1.0)))
        shares = blend_shares(sprint_shares, base_shares, w)
        key = round(w, 3)
        st = getattr(env, "_p12_terrain", None)
        if st is not None and st.get("p16_w") != key:
            st["shares"] = None          # recompute the sampler's mix with the new base shares
            st["p16_w"] = key
    else:
        shares, w = base_shares, 1.0
    out = terrain_sampler12(env, env_ids, shares, **kwargs)
    out["sprint_to_full"] = torch.tensor(w)
    return out
