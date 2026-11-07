"""Phase6 twist command: per-env speed caps from a (terrain x difficulty) grid.

Builds on :class:`.commands.XTerraVelocityCommand` without changing it.

Phase3-5 had ONE forward cap for the whole fleet, set by an exam on the flat
column only, so a robot on 10 cm blocks was commanded the same 5.7 m/s as one on
flat ground. Here each env's forward cap is

    cap_env = grid[terrain column, difficulty bin(terrain level)]

with the grid owned by ``mdp/phase6_curriculums.speed_grid_from_tracking``.
Everything that read the fleet cap now reads the env's own cap: uniform
sampling, the at-cap and probe lanes, and the high-band accumulators the exam
is scored on (``_axis_caps`` is the single place the parent reads caps from).

Also:

* dash lane: a share of FRESH episodes (robot standing at spawn) gets full
  stick, ``(cap_env, 0, 0)``, held ``dash_hold_s`` seconds -- the 100 m dash.
* speed-jump settling: after a resample the band accumulators wait
  ``band_settle_s + settle_per_mps * |cmd_x - v_x|`` seconds (0 -> 6 m/s needs
  about 4 s, not 1 s), and the segment is held long enough to be scored after
  settling (``hold_after_settle_s``), so fast commands are held longer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .commands import XTerraVelocityCommand, XTerraVelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class Phase6VelocityCommand(XTerraVelocityCommand):
    def __init__(self, cfg: "Phase6VelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        # (cols, bins) forward-cap grid, pushed in by the speed curriculum.
        # None until the curriculum first runs: the fleet cap (cfg.ranges) is used.
        self.cap_grid: torch.Tensor | None = None
        # Grid cell of each env's CURRENT episode, set when the episode starts.
        # The curriculum reads it at episode end, after the terrain curriculum
        # has already moved the env's level, so the level must be captured here.
        self.episode_cell = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.is_dash_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # True once the current episode was COMMANDED into its cell's high band
        # (cmd_x above the band threshold), whether or not any step was scored.
        # The exam counts falls over these episodes, so a robot that falls while
        # still accelerating (inside the settling window) is not invisible.
        self.episode_fast = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    # ------------------------------------------------------------------ grid
    def set_cap_grid(self, grid: torch.Tensor) -> None:
        self.cap_grid = grid.to(self.device, dtype=torch.float32)

    def _cell_index(self) -> torch.Tensor | None:
        """Grid cell (col * bins + bin) of every env, from its CURRENT level."""
        terrain = getattr(self._env.scene, "terrain", None)
        if self.cap_grid is None or terrain is None or getattr(terrain, "terrain_types", None) is None:
            return None
        bins = self.cap_grid.shape[1]
        rows = int(terrain.terrain_origins.shape[0])
        per_bin = max(1, -(-rows // bins))  # ceil(rows / bins)
        b = (terrain.terrain_levels.long() // per_bin).clamp(max=bins - 1)
        return terrain.terrain_types.long() * bins + b

    def env_caps_x(self) -> torch.Tensor:
        """Forward cap of every env (the fleet cap before the grid exists)."""
        fleet = torch.full((self.num_envs,), float(self.cfg.ranges.lin_vel_x[1]), device=self.device)
        cell = self._cell_index()
        if cell is None:
            return fleet
        return self.cap_grid.flatten()[cell]

    def _axis_caps(self):
        cap_x, cap_y, cap_yaw = super()._axis_caps()
        if self.cap_grid is None:
            return cap_x, cap_y, cap_yaw
        return self.env_caps_x(), cap_y, cap_yaw

    # -------------------------------------------------------------- resample
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        fresh = self.command_counter[env_ids] == 0  # first segment of an episode
        cell = self._cell_index()
        if cell is not None:
            self.episode_cell[env_ids] = torch.where(fresh, cell[env_ids], self.episode_cell[env_ids])

        self._resample_lanes(env_ids)          # uniform on the FLEET range + lanes (per-env caps)
        self._scale_to_env_cap(env_ids)
        self._dash_lane(env_ids, fresh)
        self._apply_terrain_speed_caps(env_ids)
        self._settle_and_hold(env_ids)
        self._mark_fast(env_ids, fresh)

    def _mark_fast(self, env_ids: torch.Tensor, fresh: torch.Tensor) -> None:
        """Flag episodes asked into the high band (same threshold as the parent's
        band: 0.75 * cap, floored at 0.5, at most 0.9 * cap). Probe envs are
        commanded beyond their cap on purpose and are left out, as in the band."""
        if env_ids.numel() == 0:
            return
        cap = self.env_caps_x()[env_ids]
        thr = torch.minimum(torch.clamp(0.75 * cap, min=0.5), 0.9 * cap)
        asked = (self.vel_command_b[env_ids, 0] > thr) & ~self.is_probe_env[env_ids]
        self.episode_fast[env_ids] = torch.where(fresh, asked, self.episode_fast[env_ids] | asked)

    def _scale_to_env_cap(self, env_ids: torch.Tensor) -> None:
        """Map the uniform forward sample from [0, fleet cap] onto [0, env cap].

        cfg.ranges.lin_vel_x[1] is the LARGEST cell cap, so uniform sampling
        covers every env; envs in slower cells are rescaled, which keeps the
        sample uniform on their own [0, cap]. Lane envs already use their own cap.
        """
        if self.cap_grid is None or env_ids.numel() == 0:
            return
        fleet = float(self.cfg.ranges.lin_vel_x[1])
        if fleet <= 0.0:
            return
        sel = ~self.is_atcap_env[env_ids] & ~self.is_probe_env[env_ids]
        ids = env_ids[sel]
        if ids.numel() == 0:
            return
        x = self.vel_command_b[ids, 0]
        cap = self.env_caps_x()[ids]
        scaled = torch.where(x > 0.0, x * (cap / fleet), x)
        self.vel_command_b[ids, 0] = scaled
        self.vel_command_w[ids, 0] = torch.where(x > 0.0, self.vel_command_w[ids, 0] * (cap / fleet),
                                                 self.vel_command_w[ids, 0])

    def _dash_lane(self, env_ids: torch.Tensor, fresh: torch.Tensor) -> None:
        self.is_dash_env[env_ids] = False
        frac = float(self.cfg.rel_dash_envs)
        if frac <= 0.0 or env_ids.numel() == 0:
            return
        sel = fresh & (torch.rand(env_ids.numel(), device=self.device) < frac)
        ids = env_ids[sel]
        if ids.numel() == 0:
            return
        cap = self.env_caps_x()[ids]
        cmd = torch.zeros(ids.numel(), 3, device=self.device)
        cmd[:, 0] = cap
        self.vel_command_b[ids] = cmd
        self.vel_command_w[ids] = cmd
        for flag in (self.is_standing_env, self.is_heading_env, self.is_world_env,
                     self.is_probe_env, self.is_axis_only_env, self.is_lowspeed_env):
            flag[ids] = False
        self.is_forward_env[ids] = True
        self.is_atcap_env[ids] = True   # it IS an at-cap command: it certifies
        self.is_dash_env[ids] = True
        self.time_left[ids] = float(self.cfg.dash_hold_s)

    def _settle_and_hold(self, env_ids: torch.Tensor) -> None:
        """Delay certification by the speed jump, and hold the segment past it.

        ``time_since_resample`` is what the parent compares with
        ``band_settle_s``; starting it negative adds the extra settling time.
        """
        k = float(self.cfg.settle_per_mps)
        if k <= 0.0 or env_ids.numel() == 0:
            return
        v_x = self.robot.data.root_link_lin_vel_b[env_ids, 0]
        jump = (self.vel_command_b[env_ids, 0] - v_x).abs()
        extra = k * jump
        self.time_since_resample[env_ids] = -extra
        need = float(self.cfg.band_settle_s) + extra + float(self.cfg.hold_after_settle_s)
        self.time_left[env_ids] = torch.maximum(self.time_left[env_ids], need)


@dataclass(kw_only=True)
class Phase6VelocityCommandCfg(XTerraVelocityCommandCfg):
    rel_dash_envs: float = 0.0
    """Share of fresh episodes that start with a full-stick dash. 0 disables."""
    dash_hold_s: float = 12.0
    """How long the dash command is held [s]."""
    settle_per_mps: float = 0.0
    """Extra band settling per m/s of forward speed jump [s/(m/s)]. 0 disables."""
    hold_after_settle_s: float = 3.0
    """Minimum scored time left in a segment after its settling [s]."""

    def build(self, env: "ManagerBasedRlEnv") -> Phase6VelocityCommand:
        return Phase6VelocityCommand(self, env)


def upgrade_to_phase6_command(env_cfg, **overrides) -> Phase6VelocityCommandCfg:
    """Swap the twist term for :class:`Phase6VelocityCommandCfg` in place,
    keeping every configured field."""
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    kw = {f.name: getattr(old, f.name) for f in _dc.fields(old)}
    kw.update(overrides)
    new = Phase6VelocityCommandCfg(**{k: v for k, v in kw.items()
                                      if k in {f.name for f in _dc.fields(Phase6VelocityCommandCfg)}})
    env_cfg.commands["twist"] = new
    return new
