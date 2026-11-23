"""Hardware-ready line: command terms ported from Manit's branch (``manit``, 22 Nov).

- :class:`RampedReferenceCommand` (Phase 6b): an acceleration-limited copy of
  ``twist`` for the tracking rewards only (3 m/s^2 up, 4 down); the policy still
  observes the raw command, so the deploy contract is unchanged.
- :class:`Phase6VelocityCommand` (Phase 6): per-env forward caps from a
  (terrain column x difficulty bin) grid, a dash lane from standstill, and
  settling time that grows with the speed jump. The grid is owned by
  :func:`.hw_curriculums.speed_grid_from_tracking`.

The two Manit modules are pasted below unchanged apart from their imports.

New on hw-clean (bottom): :class:`HwVelocityCommand` (Phase 6 + a yaw envelope
with over-asked samples) and :class:`HwReferenceCommand` (the ramped reference,
also on lateral and yaw, clamped to the envelope).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from .commands import XTerraVelocityCommand, XTerraVelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


# ---- Phase 6b: ramped reference (phase6b_commands.py) ----


class RampedReferenceCommand(CommandTerm):
    cfg: "RampedReferenceCommandCfg"

    def __init__(self, cfg: "RampedReferenceCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self._ref = torch.zeros(self.num_envs, 3, device=self.device)
        self.metrics["ref_gap_x"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._ref

    def _source(self) -> torch.Tensor:
        return self._env.command_manager.get_command(self.cfg.source)

    def _update_metrics(self) -> None:
        # mean |twist_x - twist_ref_x| over the episode (how much the ramp holds back)
        n = self._env.max_episode_length
        self.metrics["ref_gap_x"] += (self._source()[:, 0] - self._ref[:, 0]).abs() / max(n, 1)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # Only on episode reset (the own resampling time is effectively infinite):
        # the robot spawns at rest, so the reference starts from 0 forward speed.
        src = self._source()
        self._ref[env_ids, 0] = 0.0
        self._ref[env_ids, 1:] = src[env_ids, 1:]

    def _update_command(self) -> None:
        src = self._source()
        dt = float(self._env.step_dt)
        dx = src[:, 0] - self._ref[:, 0]
        speeding_up = dx * src[:, 0] > 0.0          # moving toward a larger |v| in the command's direction
        rate = torch.where(speeding_up, torch.full_like(dx, self.cfg.accel), torch.full_like(dx, self.cfg.decel)) * dt
        self._ref[:, 0] += torch.maximum(torch.minimum(dx, rate), -rate)
        self._ref[:, 1:] = src[:, 1:]


@dataclass(kw_only=True)
class RampedReferenceCommandCfg(CommandTermCfg):
    source: str = "twist"
    accel: float = 3.0
    """Forward reference acceleration when speeding up [m/s^2]."""
    decel: float = 4.0
    """Forward reference deceleration when slowing down [m/s^2]."""
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: "ManagerBasedRlEnv") -> RampedReferenceCommand:
        return RampedReferenceCommand(self, env)


# ---- Phase 6: per-cell caps (phase6_commands.py) ----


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


# ---- hw-clean (new): yaw envelope on the command and on the reward reference ----


def yaw_envelope(vx: torch.Tensor, lat_acc_max: float, wz_abs_max: float) -> torch.Tensor:
    """Largest safe |wz| at forward speed ``vx``: ``min(wz_abs_max, lat_acc_max / |vx|)``.

    In a turn the sideways acceleration is ``vx * wz``; DHAV-Hy tips at
    ~5.5 m/s^2 unloaded and ~2.6 m/s^2 with 10 kg high and 7 cm off-centre
    (project doc claude/gait-maths-23nov.md), so 2.5-3.0 m/s^2 is safe in every
    case the problem statement names."""
    return torch.clamp(lat_acc_max / vx.abs().clamp(min=1e-3), max=wz_abs_max)


class HwVelocityCommand(Phase6VelocityCommand):
    """Phase 6 twist (per-cell caps, dash lane, jump-scaled settling) whose yaw
    is drawn inside the safe envelope, except for ``over_envelope_frac`` of the
    resamples, which keep up to ``wz_abs_max``: the policy sees an over-asked
    turn and :class:`HwReferenceCommand` pays only the safe part, so it learns
    to saturate the turn instead of tipping."""

    cfg: "HwVelocityCommandCfg"

    def __init__(self, cfg: "HwVelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self.is_over_envelope = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel() == 0:
            return
        cmd = self.vel_command_b[env_ids]
        # Lateral envelope: |vy| <= vy_lim(|vx|), fading from vy_fade_lim[0] at
        # vy_fade_v[0] to vy_fade_lim[1] at vy_fade_v[1].
        (v0, v1), (l0, l1) = self.cfg.vy_fade_v, self.cfg.vy_fade_lim
        t = torch.clamp((cmd[:, 0].abs() - v0) / max(v1 - v0, 1e-6), 0.0, 1.0)
        vy_lim = l0 + (l1 - l0) * t
        vy = torch.clamp(cmd[:, 1], -vy_lim, vy_lim)
        self.vel_command_b[env_ids, 1] = vy
        self.vel_command_w[env_ids, 1] = vy
        cmd = self.vel_command_b[env_ids]
        over = torch.rand(env_ids.numel(), device=self.device) < float(self.cfg.over_envelope_frac)
        lim = yaw_envelope(cmd[:, 0], self.cfg.lat_acc_max, self.cfg.wz_abs_max)
        lim = torch.where(over, torch.full_like(lim, float(self.cfg.wz_abs_max)), lim)
        wz = torch.clamp(cmd[:, 2], -lim, lim)
        self.vel_command_b[env_ids, 2] = wz
        self.vel_command_w[env_ids, 2] = wz
        self.is_over_envelope[env_ids] = over & (cmd[:, 2].abs() > yaw_envelope(
            cmd[:, 0], self.cfg.lat_acc_max, self.cfg.wz_abs_max))


@dataclass(kw_only=True)
class HwVelocityCommandCfg(Phase6VelocityCommandCfg):
    lat_acc_max: float = 2.5
    """Sideways-acceleration envelope [m/s^2]: |wz| <= lat_acc_max / |vx|."""
    wz_abs_max: float = 1.5
    """Yaw-rate ceiling at any speed [rad/s]."""
    over_envelope_frac: float = 0.15
    """Share of resamples whose yaw may exceed the envelope (up to ``wz_abs_max``)."""
    vy_fade_v: tuple[float, float] = (2.0, 5.0)
    vy_fade_lim: tuple[float, float] = (0.5, 0.2)
    """Lateral envelope: |vy| <= vy_fade_lim[0] up to |vx| vy_fade_v[0], fading
    linearly to vy_fade_lim[1] at vy_fade_v[1] (non-steerable wheels step sideways)."""

    def build(self, env: "ManagerBasedRlEnv") -> HwVelocityCommand:
        return HwVelocityCommand(self, env)


class HwReferenceCommand(RampedReferenceCommand):
    """Manit's ramped reference plus: lateral and yaw also rate-limited, and the
    yaw clamped to the envelope at the reference's own forward speed. Rewards
    read this; the policy observes the raw ``twist``."""

    cfg: "HwReferenceCommandCfg"

    def _update_command(self) -> None:
        src = self._source()
        dt = float(self._env.step_dt)
        dx = src[:, 0] - self._ref[:, 0]
        speeding_up = dx * src[:, 0] > 0.0
        rate = torch.where(speeding_up, torch.full_like(dx, self.cfg.accel), torch.full_like(dx, self.cfg.decel)) * dt
        self._ref[:, 0] += torch.maximum(torch.minimum(dx, rate), -rate)
        for i, r in ((1, self.cfg.lat_rate), (2, self.cfg.yaw_rate)):
            step = float(r) * dt
            self._ref[:, i] += torch.clamp(src[:, i] - self._ref[:, i], -step, step)
        lim = yaw_envelope(self._ref[:, 0], self.cfg.lat_acc_max, self.cfg.wz_abs_max)
        self._ref[:, 2] = torch.clamp(self._ref[:, 2], -lim, lim)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # Episode start: the robot spawns at rest.
        self._ref[env_ids] = 0.0


@dataclass(kw_only=True)
class HwReferenceCommandCfg(RampedReferenceCommandCfg):
    lat_rate: float = 2.0
    """Lateral reference rate [m/s^2]."""
    yaw_rate: float = 4.0
    """Yaw-rate reference rate [rad/s^2]."""
    lat_acc_max: float = 2.5
    wz_abs_max: float = 1.5

    def build(self, env: "ManagerBasedRlEnv") -> HwReferenceCommand:
        return HwReferenceCommand(self, env)
