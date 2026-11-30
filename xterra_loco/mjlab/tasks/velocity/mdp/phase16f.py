"""Phase16f terms (``docs/phase16f.md``): p16e_700 continued, aimed at its remaining failures.

p16e_700 on DOD: 93/98 non-stacked sweep runs, ladder 41/44. Measured:

* 10 cm step (3 seeds, DOD; passes on the Mac): a bad step-up at 88 m drops the body to 0.26 m;
  it stays crouched (thighs ~1.5 rad, 0.29-0.31 m) for 1.5 s, steers the wrong way meanwhile,
  and the next step-up lands the trunk on the edge (0.15 m, pitch 18 deg).
* 10 cm blocks seeds 1 / 2: leave the track at 4.4-4.5 m/s held (the evaluator commands 7 m/s
  there; training only ever showed the policy the blocks tile's own limit as its command).
* ladder pay20 at 5 / 6 / 7 m/s: trunk contact 0.37-0.52 s after the command steps from 0. The same
  launch squat shows without a payload (video, 0 -> 7 m/s): the rear calves fold to -2.15 rad,
  the front thighs swing to 0 and the body drops from 0.44 to 0.31 m within 0.4 s.

Terms here:

* ``Phase16fVelocityCommand``:
  - rough lane: on rough tiles the actor sees a fast command (4 .. 7.5 m/s, what the evaluator
    sends as "max") while the rewards track a safe speed (the tile's limit, ceilinged at 3 m/s on
    blocks / steps), so the policy learns to slow down by itself when the ground is rough;
  - launch lane: an episode starts standing (0.5-1.5 s at zero command) and then the command
    steps to 3 .. 7.5 m/s observed (target: the tile's limit), as in every evaluator run.
* ``speed_cells16f``: Phase11's per-tile speed exam with per-tile floors AND ceilings.
* ``height_floor16f``: a hard ride-height floor (body below 0.37 m costs quadratically, 3x for
  the first 1.5 s after a launch): the launch squat and the step crouch.
* ``wheel_limit16f``: the wheel hard limit (40 rad/s) as a steep penalty from 39.5.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from .phase11 import speed_cells11
from .phase16d import Phase16dVelocityCommand, Phase16dVelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

ROUGH_16F = ("blocks", "steps", "curbs", "obstacles", "ridges", "rubble")


# ------------------------------------------------------------------ speed exam with floors + ceilings
def _apply_bounds(env, names, floors: dict, ceilings: dict) -> bool:
    caps = getattr(env, "_xt_speed_grid", None)
    if caps is None or len(caps) != len(names):
        return False
    changed = False
    for i, nm in enumerate(names):
        v = float(caps[i])
        lo, hi = floors.get(nm), ceilings.get(nm)
        if lo is not None:
            v = max(v, float(lo))
        if hi is not None:
            v = min(v, float(hi))
        if abs(v - float(caps[i])) > 1e-9:
            caps[i] = round(v, 3)
            changed = True
    return changed


def speed_cells16f(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, floor_by_terrain: dict | None = None,
                   ceiling_by_terrain: dict | None = None, **kwargs) -> dict[str, torch.Tensor]:
    """``speed_cells11`` whose per-tile limit stays within [floor, ceiling] (before and after the exam,
    so a warm start's stored grid is bounded at once)."""
    floors, ceilings = floor_by_terrain or {}, ceiling_by_terrain or {}
    names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains.keys())
    _apply_bounds(env, names, floors, ceilings)
    out = speed_cells11(env, env_ids, **kwargs)
    if _apply_bounds(env, names, floors, ceilings):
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
        out[f"cap/{nm}"] = env._xt_speed_grid[i]
    return out


# ------------------------------------------------------------------ command: rough lane + launch lane
def _rough_table(env, names_rough) -> torch.Tensor | None:
    terrain = getattr(env.scene, "terrain", None)
    if terrain is None or getattr(terrain, "terrain_types", None) is None:
        return None
    names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    table = torch.tensor([n in names_rough for n in names], dtype=torch.bool, device=env.device)
    return table[terrain.terrain_types.long().clamp(0, len(names) - 1)]


class Phase16fVelocityCommand(Phase16dVelocityCommand):
    cfg: "Phase16fVelocityCommandCfg"

    def __init__(self, cfg: "Phase16fVelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.is_rough_env = torch.zeros(n, dtype=torch.bool, device=dev)
        self.is_launch_env = torch.zeros(n, dtype=torch.bool, device=dev)
        self.launch_hold = torch.zeros(n, device=dev)
        self.launch_t = torch.full((n,), 1.0e3, device=dev)      # time since the launch step (s)
        self.launch_obs = torch.zeros(n, device=dev)
        self.launch_tgt = torch.zeros(n, device=dev)
        self.metrics["rough_frac"] = torch.zeros(n, device=dev)
        self.metrics["launch_frac"] = torch.zeros(n, device=dev)
        self._in_reset = False

    def reset(self, env_ids=None):
        """Episode start: mjlab resamples here, before it zeroes ``episode_length_buf``."""
        self._in_reset = True
        try:
            return super().reset(env_ids)
        finally:
            self._in_reset = False

    # -------------------------------------------------------------- lanes
    def _eligible(self, env_ids: torch.Tensor) -> torch.Tensor:
        ok = ~self.is_back_env[env_ids] & ~self.is_turn_env[env_ids] & ~self.is_standing_env[env_ids]
        ok &= ~self.is_probe_env[env_ids] & ~self.is_world_env[env_ids]
        return ok

    def _set_fast(self, ids: torch.Tensor, obs: torch.Tensor, tgt: torch.Tensor) -> None:
        self.vel_command_b[ids, 0] = tgt
        self.vel_command_w[ids, 0] = tgt
        self.obs_x[ids] = obs
        self.is_fullstick_env[ids] = True

    def _rough_lane(self, env_ids: torch.Tensor) -> None:
        self.is_rough_env[env_ids] = False
        frac = float(self.cfg.rel_rough_envs)
        rough = _rough_table(self._env, self.cfg.rough_terrains)
        if frac <= 0.0 or rough is None:
            return
        sel = rough[env_ids] & self._eligible(env_ids) & (self.vel_command_b[env_ids, 0] > 0.3)
        sel &= torch.rand(env_ids.numel(), device=self.device) < frac
        ids = env_ids[sel]
        if ids.numel() == 0:
            return
        tgt = self.env_caps_x()[ids]
        lo, hi = float(self.cfg.rough_obs_min), float(self.cfg.stick_max)
        obs = torch.maximum(tgt, lo + torch.rand_like(tgt) * (hi - lo))
        self._set_fast(ids, obs, tgt)
        self.is_rough_env[ids] = True

    def _launch_lane(self, env_ids: torch.Tensor) -> None:
        self.is_launch_env[env_ids] = False
        if not self._in_reset:
            return
        start = env_ids
        frac = float(self.cfg.rel_launch_envs)
        if frac <= 0.0 or start.numel() == 0:
            return
        ids = start[self._eligible(start) & (torch.rand(start.numel(), device=self.device) < frac)]
        if ids.numel() == 0:
            return
        n = ids.numel()
        lo, hi = float(self.cfg.launch_vx_min), float(self.cfg.stick_max)
        obs = lo + torch.rand(n, device=self.device) * (hi - lo)
        tgt = torch.minimum(obs, self.env_caps_x()[ids])
        self.launch_obs[ids] = obs
        self.launch_tgt[ids] = tgt
        h0, h1 = self.cfg.launch_hold_s
        self.launch_hold[ids] = h0 + torch.rand(n, device=self.device) * (h1 - h0)
        self.launch_t[ids] = -self.launch_hold[ids]
        self.vel_command_b[ids] = 0.0
        self.vel_command_w[ids] = 0.0
        self.obs_x[ids] = 0.0
        self.is_fullstick_env[ids] = True
        if hasattr(self, "is_straight_env"):
            self.is_straight_env[ids] = False
        self.is_line_env[ids] = False
        self.is_heading_env[ids] = False
        self.is_launch_env[ids] = True

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel():
            self._rough_lane(env_ids)
            self._launch_lane(env_ids)
        self._target_dirty = True

    def _update_command(self) -> None:
        super()._update_command()
        self.launch_t += float(self._env.step_dt)
        if not bool(self.is_launch_env.any()):
            return
        hold = self.is_launch_env & (self.launch_t < 0.0)
        go = self.is_launch_env & (self.launch_t >= 0.0)
        if bool(hold.any()):
            ids = hold.nonzero(as_tuple=False).squeeze(-1)
            self.vel_command_b[ids] = 0.0
            self.vel_command_w[ids] = 0.0
            self.obs_x[ids] = 0.0
        if bool(go.any()):
            ids = go.nonzero(as_tuple=False).squeeze(-1)
            self._set_fast(ids, self.launch_obs[ids], self.launch_tgt[ids])
            self.vel_command_b[ids, 1:] = 0.0
            self.vel_command_w[ids, 1:] = 0.0
            self.is_launch_env[ids] = False         # launched; launch_t keeps counting from 0
        self._target_dirty = True

    def since_launch(self) -> torch.Tensor:
        """Seconds since this env's launch step (large if none; negative while holding)."""
        return self.launch_t

    def _update_metrics(self) -> None:
        super()._update_metrics()
        n = max(int(self._env.max_episode_length), 1)
        self.metrics["rough_frac"] += self.is_rough_env.float() / n
        self.metrics["launch_frac"] += self.is_launch_env.float() / n


@dataclass(kw_only=True)
class Phase16fVelocityCommandCfg(Phase16dVelocityCommandCfg):
    rel_rough_envs: float = 0.6
    """Share of forward segments on rough tiles that see a fast command but track the tile's limit."""
    rough_terrains: tuple = ROUGH_16F
    rough_obs_min: float = 4.0
    rel_launch_envs: float = 0.25
    """Share of episodes that start standing and then step to a fast command."""
    launch_vx_min: float = 3.0
    launch_hold_s: tuple = (0.5, 1.5)

    def build(self, env: "ManagerBasedRlEnv") -> Phase16fVelocityCommand:
        return Phase16fVelocityCommand(self, env)


def upgrade_to_phase16f_command(env_cfg, **overrides) -> Phase16fVelocityCommandCfg:
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    kw = {f.name: getattr(old, f.name) for f in _dc.fields(old)}
    kw.update(overrides)
    names = {f.name for f in _dc.fields(Phase16fVelocityCommandCfg)}
    new = Phase16fVelocityCommandCfg(**{k: v for k, v in kw.items() if k in names})
    env_cfg.commands["twist"] = new
    return new


# ------------------------------------------------------------------ posture + wheel limit
def height_floor16f(env: "ManagerBasedRlEnv", height_sensor_name: str = "base_clearance", floor: float = 0.37,
                    scale: float = 0.05, command_name: str = "twist", launch_s: float = 1.5,
                    launch_gain: float = 3.0) -> torch.Tensor:
    """((floor - h) / scale)^2 below the floor, upright-gated; ``launch_gain`` x for ``launch_s`` after a launch."""
    h = env.scene[height_sensor_name].data.heights.mean(dim=1)
    pen = ((float(floor) - h).clamp(min=0.0) / float(scale)).square().clamp(max=25.0)
    up = (-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    term = env.command_manager.get_term(command_name)
    gain = torch.ones_like(pen)
    if hasattr(term, "since_launch"):
        t = term.since_launch()
        gain = torch.where((t >= 0.0) & (t < float(launch_s)), torch.full_like(gain, float(launch_gain)), gain)
    return torch.nan_to_num(pen * up * gain, nan=0.0)


def wheel_limit16f(env: "ManagerBasedRlEnv", wheel_cfg: SceneEntityCfg, limit: float = 40.0,
                   margin: float = 0.5) -> torch.Tensor:
    """sum over wheels of ((|omega| - (limit - margin)) / margin)^2: 0 at 39.5, 1 per wheel at 40, 4 at 40.5."""
    w = env.scene[wheel_cfg.name].data.joint_vel[:, wheel_cfg.joint_ids].abs()
    pen = ((w - (float(limit) - float(margin))).clamp(min=0.0) / float(margin)).square()
    return torch.nan_to_num(pen.sum(dim=1).clamp(max=100.0), nan=0.0)
