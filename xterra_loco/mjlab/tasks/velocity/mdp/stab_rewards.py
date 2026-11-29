"""Phase4-Stab terms (Claude + Codex round 20, 23 Nov).

``straight_course_error`` is ported unchanged from Codex's Phase 7 (hsl-soumil-old
``mdp/course_rewards.py``): cross-track distance from the line at the start of a continuous straight
request. ``payload_ps_uniform`` spreads the PS payload through the envelope on top of the nine exact
cases (``deploy_payload.payload_full_extent_cases``).
"""

from __future__ import annotations

import torch
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .deploy_payload import enroll_cohort, mount_scale, payload_whole_body_com


class straight_course_error(ManagerTermBase):
    """Cross-track distance from the heading at the start of a continuous straight request."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.active = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.origin = torch.zeros(env.num_envs, 2, device=env.device)
        self.normal = torch.zeros_like(self.origin)

    def reset(self, env_ids=None):
        self.active[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env, command_name):
        data = env.scene["robot"].data
        cmd = env.command_manager.get_command(command_name)
        straight = (cmd[:, 0] > 1.) & (cmd[:, 1:].abs().amax(dim=1) < 0.02)
        start = (straight & ~self.active)[:, None]
        xy, yaw = data.root_link_pos_w[:, :2], data.heading_w
        self.origin = torch.where(start, xy, self.origin)
        self.normal = torch.where(start, torch.stack((-yaw.sin(), yaw.cos()), dim=1), self.normal)
        self.active.copy_(straight)
        offset = ((xy - self.origin) * self.normal).sum(dim=1).abs()
        return straight * (offset - 0.15).clamp(0., 3.)


@requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat",
                       recompute=RecomputeLevel.set_const)
def payload_ps_uniform(
    env,
    env_ids: torch.Tensor | None,
    frac: float = 0.5,
    mass_range: tuple[float, float] = (10.0, 12.0),
    shift_xy: float = 0.07,
    shift_z: tuple[float, float] = (0.07, 0.14),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
    severity_attr: str | None = None,
) -> None:
    """On ``frac`` of the resetting envs that carry no exact case (``env._xt_full_case == -1``): a 10-12 kg
    top payload placed so the WHOLE robot's COM moves uniformly within +-7 cm x / y and +7..+14 cm z.
    Must run after ``payload_full_cases``. ``severity_attr`` (Stab5 payload curriculum): mass and shifts
    scaled by ``s``; loaded envs flagged in ``env._xt_loaded``."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    s = 1.0 if severity_attr is None else float(getattr(env, severity_attr, 1.0))
    if s <= 0.0:
        return
    mark = getattr(env, "_xt_full_case", None)
    free = env_ids if mark is None else env_ids[mark[env_ids] < 0]
    pure = getattr(env, "_xt_pure", None)
    if pure is not None:
        free = free[~pure[free]]                               # sprint rehearsal envs stay unloaded
    pick = free[torch.rand(free.numel(), device=env.device) < frac]
    if pick.numel() == 0:
        return
    loaded = getattr(env, "_xt_loaded", None)
    if loaded is not None:
        loaded[pick] = True
    sev_at = getattr(env, "_xt_sev_at_reset", None)
    if sev_at is not None:
        sev_at[pick] = s
    enroll_cohort(env, pick)
    # Fixed mount, lighter mass (Codex r30); mass_range should be a single value for an exact mount.
    k = mount_scale(s, float(mass_range[0]))
    payload_whole_body_com(env, pick, mass_range=(mass_range[0] * s, mass_range[1] * s),
                           shift_x=(-shift_xy * k, shift_xy * k), shift_y=(-shift_xy * k, shift_xy * k),
                           shift_z=(shift_z[0] * k, shift_z[1] * k), zero_frac=0.0,
                           corner_frac=0.0, asset_cfg=asset_cfg)


class yaw_rate_bias(ManagerTermBase):
    """Codex round 24: min(|EMA_tau(wz - wz_cmd)|, cap) on straight fast commands on the flat column. A
    persistent yaw-rate bias (lateral payload: +0.19 rad/s at 6 m/s, Stab2-150) survives the per-step yaw
    tracking reward because the instantaneous yaw rate oscillates (RMS 0.47 rad/s); the EMA isolates the
    bias. Gate: the robot is on a ``flat`` tile now, cmd vx > ``min_vx``, |vy_cmd| and |wz_cmd| <
    ``straight_tol``. The EMA resets on episode reset and whenever the gate is closed."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.ema = torch.zeros(env.num_envs, device=env.device)
        self.on = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.ema[ids] = 0.0
        self.on[ids] = False

    def __call__(self, env, command_name, tau_s: float = 0.5, cap: float = 0.5, min_vx: float = 3.5,
                 straight_tol: float = 0.02, terrain_name: str = "flat"):
        cmd = env.command_manager.get_command(command_name)
        wz = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
        gate = (cmd[:, 0] > min_vx) & (cmd[:, 1].abs() < straight_tol) & (cmd[:, 2].abs() < straight_tol)
        gen = getattr(getattr(env.cfg.scene, "terrain", None), "terrain_generator", None)
        if gen is not None and getattr(gen, "curriculum", False) and terrain_name in gen.sub_terrains:
            # Codex round 25: the tile UNDER the robot now (aimed crossings leave the flat column).
            col = list(gen.sub_terrains.keys()).index(terrain_name)
            term = env.command_manager.get_term(command_name)
            tiles = term.current_tiles() if hasattr(term, "current_tiles") else None
            cur = env.scene.terrain.terrain_types if tiles is None else tiles[1]
            gate = gate & (cur == col)
        a = min(env.step_dt / max(tau_s, 1e-6), 1.0)
        err = wz - cmd[:, 2]
        fresh = gate & ~self.on
        self.ema = torch.where(fresh, err, torch.where(gate, (1 - a) * self.ema + a * err, torch.zeros_like(err)))
        self.on.copy_(gate)
        return gate.float() * self.ema.abs().clamp(max=cap)


def loaded_pitch_rate(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Codex round 35: |body-frame pitch rate| [rad/s] on episodes that carry a payload (``env._xt_loaded``,
    set by the payload events), 0 elsewhere; no speed gate. Loaded sweep 23 Nov: with 10 kg 7 cm forward,
    Stab2-250 peaks 30-36 deg nose-down (a 30.6 deg dip at the launch) where teammate A's Robust3 peaks 13-15 deg;
    Robust3 pays -0.6 |pitch rate| inside its gated body-motion term."""
    w = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 1].abs()
    loaded = getattr(env, "_xt_loaded", None)
    if loaded is None:
        return torch.zeros_like(w)
    return w * loaded.to(w.dtype)


@requires_model_fields("body_mass", "body_ipos", "body_inertia", "body_iquat",
                       recompute=RecomputeLevel.set_const)
def pure_nominal(env, env_ids: torch.Tensor | None,
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",))) -> None:
    """Stab5 sprint rehearsal: the trunk of the pure-sprint envs back to its nominal mass / inertia (undoes the
    background trunk randomisation, ``base_inertia``). Must run after every payload event."""
    pure = getattr(env, "_xt_pure", None)
    if pure is None or env_ids is None:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    ids = env_ids[pure[env_ids]]
    if ids.numel():
        payload_whole_body_com(env, ids, mass_range=(0.0, 0.0), zero_frac=1.0, corner_frac=0.0,
                               asset_cfg=asset_cfg)
