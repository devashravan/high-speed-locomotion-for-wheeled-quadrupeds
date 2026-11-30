"""Base-pose (height / pitch / roll) command generator.

Extends the task command interface from the 3-D velocity command to a 6-D
``[v_x, v_y, ω_z, h, pitch, roll]`` command WITHOUT widening the velocity
command tensor: the pose triplet is a separate command term (``base_pose``)
with its own observation term, so the HIM obs contract (``command`` first,
3-dim) and the estimator's command-drop slice stay untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

# Twist command modes (``XTerraVelocityCommandCfg.command_mode_shares``), in
# the order ``XTerraVelocityCommand.command_mode`` indexes them.
_COMMAND_MODES = ("x", "x_yaw", "x_y", "all")


class UniformBasePoseCommand(CommandTerm):
    """Uniform base-pose command ``(height, pitch, roll)``.

    * ``height`` is TERRAIN-RELATIVE (metres above the local ground) — the
      tracking reward measures it against a terrain-clearance sensor, so the
      same command semantics carry from flat to uneven terrain.
    * ``pitch``/``roll`` are gravity-referenced (rad): the commanded trunk
      attitude relative to the world horizontal. Sign convention: positive
      ``pitch`` tips the base ``+x`` axis DOWNWARD (projected-gravity x goes
      positive); positive ``roll`` tips ``+y`` downward.

    Sampling lanes per resample (in precedence order):

    1. ``rel_default_envs`` pinned to the nominal pose ``(default_height, 0, 0)``.
    2. Of the rest, ``rel_level_envs`` get zero pitch/roll (pure height cmd).
    3. The remainder sample all three uniformly from ``ranges``.
    """

    cfg: UniformBasePoseCommandCfg

    def __init__(self, cfg: UniformBasePoseCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        # command[:, 0] is a DEVIATION from cfg.default_height (nominal); 0 = nominal.
        self.pose_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_orientation"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return (
            f"UniformBasePoseCommand:\n"
            f"\theight range: {self.cfg.ranges.height} (default {self.cfg.default_height})\n"
            f"\tpitch range: {self.cfg.ranges.pitch}\n"
            f"\troll range: {self.cfg.ranges.roll}"
        )

    @property
    def command(self) -> torch.Tensor:
        """The commanded base pose ``[N, 3] = (height, pitch, roll)``."""
        return self.pose_command_b

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        r = torch.empty(len(env_ids), device=self.device)
        self.pose_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.height)
        self.pose_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.pitch)
        self.pose_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.roll)
        # Lane 2: zero pitch/roll (pure height commands).
        level = torch.empty(len(env_ids), device=self.device).uniform_(0.0, 1.0) <= self.cfg.rel_level_envs
        self.pose_command_b[env_ids[level], 1:] = 0.0
        # Lane 1: pinned nominal pose.
        nominal = torch.empty(len(env_ids), device=self.device).uniform_(0.0, 1.0) <= self.cfg.rel_default_envs
        nominal_ids = env_ids[nominal]
        self.pose_command_b[nominal_ids, 0] = 0.0  # 0 deviation = nominal height
        self.pose_command_b[nominal_ids, 1:] = 0.0

    def _update_command(self) -> None:
        pass

    def _update_metrics(self) -> None:
        # Terrain-relative height from the base clearance sensor; world z is
        # the flat-ground-exact fallback.
        base_z = self.robot.data.root_link_pos_w[:, 2]
        if self.cfg.height_sensor_name is not None:
            sensor = self._env.scene[self.cfg.height_sensor_name]
            height = sensor.data.heights.mean(dim=1)
        else:
            height = base_z
        # command[:, 0] is a deviation; target height = nominal + deviation.
        target_h = self.cfg.default_height + self.pose_command_b[:, 0]
        self.metrics["error_height"] = torch.abs(height - target_h)
        # Projected gravity vs the commanded-attitude gravity target
        # (derivation in mdp.rewards.orientation_command).
        pitch_cmd, roll_cmd = self.pose_command_b[:, 1], self.pose_command_b[:, 2]
        g_target_x = torch.sin(pitch_cmd)
        g_target_y = -torch.sin(roll_cmd) * torch.cos(pitch_cmd)
        g = self.robot.data.projected_gravity_b
        self.metrics["error_orientation"] = torch.sqrt(
            torch.square(g[:, 0] - g_target_x) + torch.square(g[:, 1] - g_target_y)
        )


@dataclass(kw_only=True)
class UniformBasePoseCommandCfg(CommandTermCfg):
    """Config for :class:`UniformBasePoseCommand`."""

    entity_name: str = "robot"

    @dataclass
    class Ranges:
        height: tuple[float, float] = (0.20, 0.45)
        """Height command bounds [m] — a DEVIATION from ``default_height``
        (see :attr:`height_is_deviation`); 0 = the nominal stance height."""
        pitch: tuple[float, float] = (-0.3, 0.3)
        """Pitch command bounds [rad]; positive tips +x downward."""
        roll: tuple[float, float] = (-0.2, 0.2)
        """Roll command bounds [rad]; positive tips +y downward."""

    ranges: Ranges = field(default_factory=Ranges)

    default_height: float = 0.38
    """Nominal terrain-relative stance height [m] the height command deviates
    from. NOT itself a command value — the nominal command is 0."""

    rel_default_envs: float = 0.3
    """Fraction of envs pinned to the nominal pose each resample."""

    rel_level_envs: float = 0.5
    """Fraction of non-pinned envs with zero pitch/roll (pure height cmd)."""

    height_sensor_name: str | None = None
    """``TerrainHeightSensor`` used for the measured-height metric (terrain-
    relative). None falls back to world z — exact on flat ground."""

    def build(self, env: ManagerBasedRlEnv) -> UniformBasePoseCommand:
        return UniformBasePoseCommand(self, env)


class XTerraVelocityCommand(UniformVelocityCommand):
    """mjlab's velocity command + commanded-net-displacement metrics.

    Accumulates the WORLD-frame displacement the command stream asked for:
    ``expected_net_{dx,dy} += R(yaw_t) @ cmd_xy * dt`` each step (raw metres,
    unlike the normalized ``error_vel_*`` metrics); the tracking curriculum's
    traversal exam compares actual net displacement against it. Uses the
    ACTUAL yaw, so circling or spinning collapses the expected net toward
    zero. Zeroed per episode by the standard metric reset; the curriculum
    reads pre-zero values.
    """

    def __init__(self, cfg: "XTerraVelocityCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        z = lambda: torch.zeros(self.num_envs, device=self.device)  # noqa: E731
        self.metrics["expected_net_dx"] = z()
        self.metrics["expected_net_dy"] = z()
        # Per-step tracking-error accumulators for the speed curriculum's gate.
        # MOVING excludes standing/low-command steps so a standing leg cannot
        # deflate the promotion signal. BAND accumulators are PER AXIS: a step
        # enters axis a's band when |cmd_a| is near THAT axis's own cap, and only
        # the axis-a error component is scored. Both an error sum and a
        # COMMAND-MAGNITUDE sum are kept so the curriculum forms a pooled
        # RELATIVE error (sum|err| / sum|cmd|); an absolute threshold silently
        # tightens as the cap grows (0.35 m/s is 36% at cap 1.0, 22% at cap 1.7).
        # Divided in mdp.curriculums.speed_levels; zeroed per episode by the
        # standard metric reset (the curriculum reads pre-zero values).
        self.metrics["moving_err_sum"] = z()
        self.metrics["moving_cnt"] = z()
        # TWO bands per axis. The HIGH band feeds the promotion gate. Each band
        # carries its own error statistic and its own std coefficient (see
        # mdp.curriculums), so slow-speed tracking sets the std used for slow
        # commands instead of inheriting one fitted on 3-4 m/s behaviour.
        # A third, MID band covers the gap between them (``low_band_ceil`` up to
        # the high band's threshold), so tracking below the cap is measured too.
        for _a in ("x", "y", "yaw"):
            for _b in ("band", "lo", "mid"):
                self.metrics[f"{_b}_{_a}_err"] = z()
                self.metrics[f"{_b}_{_a}_mag"] = z()
                self.metrics[f"{_b}_{_a}_cnt"] = z()
            # Steps COMMANDED in the high band, settle time included: marks an
            # episode as near-cap from its first band command, so a fall while
            # accelerating to it still counts (``band_*_cnt`` skips the settle).
            self.metrics[f"band_{_a}_seen"] = z()
        # PROBE lane (E2): a small fraction of envs get a command ABOVE their own
        # cap on ONE axis. They train normally but never certify (excluded from
        # every band accumulator below), so the cap is not a hard ceiling on
        # experience. Bounded by ``probe_gain``/``probe_abs``; one axis per env,
        # so probing cannot walk the box to a 3-axis corner.
        self.is_probe_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_lowspeed_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        # SPRINT lane: envs commanded straight ahead from ``sprint_range``
        # whatever their cap. Like probes they never certify; their achieved
        # forward speed is logged (mean = sprint_v_sum / sprint_cnt).
        self.is_sprint_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.metrics["sprint_v_sum"] = z()
        self.metrics["sprint_cnt"] = z()
        self.is_atcap_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        # OVER-CAP lane (``overcap_terrains``): envs on a rough column commanded
        # forward between their column's cap and the fleet's top cap. The actor
        # sees that command; the rewards and the row exam score them against
        # ``overcap_ref_xy`` (the command clipped to the column's cap, set at
        # each resample), so the best return is the terrain's own speed. They
        # never certify a cap.
        self.is_overcap_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.overcap_ref_xy = torch.zeros(self.num_envs, 2, device=self.device)
        # TURN-PRIORITY lane (``rel_turn_envs``): a yaw command past the turn
        # limit. The actor sees it; the rewards and the row exam score forward
        # at ``max_turn_accel / |wz|`` (``reward_command``). Never certify.
        self.is_turn_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if float(getattr(cfg, "rel_turn_envs", 0.0)) > 0.0:
            if getattr(cfg, "max_turn_accel", None) is None:
                raise ValueError("XTerraVelocityCommand: rel_turn_envs needs max_turn_accel.")
            if cfg.init_velocity_prob:
                # Same desync: the lane rewrites vel_command_b after super().
                raise ValueError(
                    "XTerraVelocityCommand: rel_turn_envs and init_velocity_prob "
                    "cannot both be enabled."
                )
            self.metrics["turn_wz_frac_sum"] = z()
            self.metrics["turn_vx_frac_sum"] = z()
            self.metrics["turn_n"] = z()
        # OBSTACLE HOLD (``overcap_hold_s``): seconds since an over-cap env last
        # touched an obstacle (inf: not this episode). Its reference is the
        # column's cap only while this is under the hold.
        self.obstacle_age = torch.full((self.num_envs,), float("inf"), device=self.device)
        if getattr(cfg, "overcap_hold_s", None) is not None:
            if not getattr(cfg, "overcap_terrains", None):
                raise ValueError("XTerraVelocityCommand: overcap_hold_s needs overcap_terrains.")
            self.metrics["obst_v_frac_sum"] = z()
            self.metrics["obst_n"] = z()
            self.metrics["obst_hits"] = z()
        self.is_axis_only_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.probe_axis = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        # Seconds since this env's twist command was last resampled. The band
        # accumulators skip the first ``band_settle_s`` of every segment, so the
        # speed gate scores steady-state tracking, not the catch-up transient.
        self.time_since_resample = torch.zeros(self.num_envs, device=self.device)
        # Each segment's settle (s): ``band_settle_s``, plus the speed step over
        # ``band_settle_accel`` when that is set (see ``_set_settle``).
        settle = float(getattr(cfg, "band_settle_s", 0.0))
        accel = float(getattr(cfg, "band_settle_accel", 0.0))
        settle_max = float(getattr(cfg, "band_settle_max_s", 0.0))
        if accel < 0.0 or (accel > 0.0 and settle_max <= settle):
            raise ValueError(
                "XTerraVelocityCommand: need band_settle_accel = 0 (fixed settle) or "
                f"> 0 with band_settle_max_s > band_settle_s, got {accel}, {settle_max}, {settle}"
            )
        self.settle_s = torch.full((self.num_envs,), settle, device=self.device)
        # Per-terrain-column forward cap [num_cols] and reverse limit, written
        # by the ``column_speed_and_terrain_levels`` curriculum. None = one
        # fleet-wide cap from ``cfg.ranges.lin_vel_x``.
        self.column_cap_x: torch.Tensor | None = None
        self.column_x_reverse: float = float("inf")
        if float(getattr(cfg, "rel_probe_envs", 0.0)) > 0.0 and cfg.init_velocity_prob:
            # Desync: the probe (and the per-env rescale) rewrite vel_command_b
            # after super()._resample_command seeded the root velocity in sim.
            raise ValueError(
                "XTerraVelocityCommand: rel_probe_envs and init_velocity_prob "
                "cannot both be enabled."
            )
        if getattr(cfg, "sprint_terrains", None) and cfg.init_velocity_prob:
            # Same desync: the sprint lane rewrites vel_command_b after super().
            raise ValueError(
                "XTerraVelocityCommand: sprint_terrains and init_velocity_prob "
                "cannot both be enabled."
            )
        if float(getattr(cfg, "rel_atcap_envs", 0.0)) > 0.0 and cfg.init_velocity_prob:
            # Same desync: the at-cap lane rewrites vel_command_b after super()
            # seeded the root velocity from the pre-pin command.
            raise ValueError(
                "XTerraVelocityCommand: rel_atcap_envs and init_velocity_prob "
                "cannot both be enabled."
            )
        # Command modes: which of (y, yaw) a segment keeps, per resample.
        # Cumulative shares in _COMMAND_MODES order; None = off (every axis kept).
        self._mode_cdf: torch.Tensor | None = None
        shares = dict(getattr(cfg, "command_mode_shares", None) or {})
        if shares:
            unknown = sorted(set(shares) - set(_COMMAND_MODES))
            if unknown:
                raise ValueError(
                    f"XTerraVelocityCommand: command_mode_shares {unknown} not in {list(_COMMAND_MODES)}"
                )
            if any(float(v) < 0.0 for v in shares.values()) or sum(shares.values()) <= 0.0:
                raise ValueError(f"XTerraVelocityCommand: bad command_mode_shares {shares}")
            p = torch.tensor([float(shares.get(m, 0.0)) for m in _COMMAND_MODES], device=self.device)
            self._mode_cdf = torch.cumsum(p / p.sum(), dim=0)
        if self._mode_cdf is not None and cfg.init_velocity_prob:
            # Same desync: the modes rewrite vel_command_b after super().
            raise ValueError(
                "XTerraVelocityCommand: command_mode_shares and init_velocity_prob "
                "cannot both be enabled."
            )
        self.command_mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # Launch lane (``rel_launch_envs``): 0 off, 1 resting, 2 the step
        # after the rest. Logged at ``launch_score_s`` into each step:
        # launch_frac_sum / launch_n is the mean v_x / cmd_x, launch_stall /
        # launch_n the share below 30 %.
        self.launch_phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        if float(getattr(cfg, "rel_launch_envs", 0.0)) > 0.0:
            self.metrics["launch_frac_sum"] = z()
            self.metrics["launch_stall"] = z()
            self.metrics["launch_n"] = z()
            if cfg.init_velocity_prob:
                # Same desync: the lane rewrites vel_command_b after super().
                raise ValueError(
                    "XTerraVelocityCommand: rel_launch_envs and init_velocity_prob "
                    "cannot both be enabled."
                )
            lo, hi = (float(v) for v in cfg.launch_rest_s)
            if not 0.0 < lo <= hi or not 0.0 <= float(cfg.launch_band_frac) <= 0.25:
                raise ValueError(
                    "XTerraVelocityCommand: need 0 < launch_rest_s[0] <= launch_rest_s[1] "
                    f"and 0 <= launch_band_frac <= 0.25, got {cfg.launch_rest_s}, {cfg.launch_band_frac}"
                )

    def _axis_caps(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The current per-axis command ceiling, broadcast to ``[num_envs]``.

        Forward: the env's terrain column's cap when ``column_cap_x`` is set,
        otherwise one ceiling for the whole fleet from ``cfg.ranges``. Lateral
        and yaw: always fleet-wide.
        """
        rng = self.cfg.ranges
        one = torch.ones(self.num_envs, device=self.device)
        col_cap = self._env_column_cap_x()
        return (
            col_cap if col_cap is not None else one * float(rng.lin_vel_x[1]),
            one * float(rng.lin_vel_y[1]),
            one * float(rng.ang_vel_z[1]),
        )

    def _env_column_cap_x(self) -> torch.Tensor | None:
        """``[num_envs]`` forward cap of each env's terrain column, or None."""
        if self.column_cap_x is None:
            return None
        types = self._env.scene.terrain.terrain_types.long()
        return self.column_cap_x.to(self.device)[types]

    def _apply_command_modes(self, env_ids: torch.Tensor) -> None:
        """Draw each env's command mode (``cfg.command_mode_shares``) and zero
        the axes it does not use: ``x`` keeps vx only, ``x_yaw`` drops vy,
        ``x_y`` drops yaw, ``all`` keeps the three. Runs on the uniform draw,
        before the lanes: at-cap and low-speed keep the mode (they rewrite vx /
        the xy speed), axis-only and sprint overwrite the whole command.
        Heading envs keep their yaw (the heading controller sets it)."""
        if self._mode_cdf is None or env_ids.numel() == 0:
            return
        u = torch.rand(env_ids.numel(), device=self.device)
        mode = torch.searchsorted(self._mode_cdf, u, right=True).clamp(max=len(_COMMAND_MODES) - 1)
        self.command_mode[env_ids] = mode
        keep_y = (mode == _COMMAND_MODES.index("x_y")) | (mode == _COMMAND_MODES.index("all"))
        keep_yaw = (mode == _COMMAND_MODES.index("x_yaw")) | (mode == _COMMAND_MODES.index("all"))
        keep_yaw |= self.is_heading_env[env_ids]
        zero = torch.zeros(env_ids.numel(), device=self.device)
        for axis, keep in ((1, keep_y), (2, keep_yaw)):
            v = torch.where(keep, self.vel_command_b[env_ids, axis], zero)
            self.vel_command_b[env_ids, axis] = v
            self.vel_command_w[env_ids, axis] = v

    def _resample_column_x(self, env_ids: torch.Tensor) -> None:
        """Redraw forward commands uniformly on ``[-min(rev, cap), cap]`` with
        each env's own column cap (mjlab's sampler only knows one range)."""
        col_cap = self._env_column_cap_x()
        if col_cap is None or env_ids.numel() == 0:
            return
        hi = col_cap[env_ids]
        lo = -torch.clamp(hi, max=self.column_x_reverse)
        x = lo + torch.rand_like(hi) * (hi - lo)
        x = torch.where(self.is_forward_env[env_ids], x.abs(), x)
        self.vel_command_b[env_ids, 0] = x
        self.vel_command_w[env_ids, 0] = x

    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        # A new episode never starts on a launch step: the rest is part of it.
        if isinstance(env_ids, torch.Tensor):
            self.launch_phase[env_ids] = 0
        self.obstacle_age[env_ids] = float("inf")
        return super().reset(env_ids)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self._resample_lanes(env_ids)
        self._apply_launch_lane(env_ids)
        self._apply_turn_lane(env_ids)
        self._apply_speed_coupling(env_ids)
        self._apply_terrain_speed_caps(env_ids)
        self._set_overcap_reference(env_ids)
        self._set_settle(env_ids)

    def _apply_launch_lane(self, env_ids: torch.Tensor) -> None:
        """Launch lane (``rel_launch_envs``), after every other lane. An env
        whose rest just ended gets the step: straight ahead on
        ``[(1 - launch_band_frac) * cap_x, cap_x]``, y = yaw = 0, for a normal
        ``resampling_time_range``. Of the others, ``rel_launch_envs`` start a
        rest: zero command (a standing env) for ``launch_rest_s``. Both leave
        every other lane, heading and world-frame envs included."""
        frac = float(getattr(self.cfg, "rel_launch_envs", 0.0))
        if frac <= 0.0 or env_ids.numel() == 0:
            return
        phase = self.launch_phase[env_ids]
        go = env_ids[phase == 1]
        rest = env_ids[(phase != 1) & (torch.rand(env_ids.numel(), device=self.device) < frac)]
        self.launch_phase[env_ids] = 0
        ids = torch.cat([go, rest])
        if ids.numel() == 0:
            return
        for flag in (
            self.is_probe_env, self.is_lowspeed_env, self.is_sprint_env, self.is_atcap_env,
            self.is_overcap_env, self.is_axis_only_env, self.is_heading_env, self.is_world_env,
        ):
            flag[ids] = False
        cmd = torch.zeros(ids.numel(), 3, device=self.device)
        if go.numel() > 0:
            cap = self._axis_caps()[0][go]
            f = float(self.cfg.launch_band_frac)
            cmd[: go.numel(), 0] = cap * (1.0 - f * torch.rand_like(cap))
            # An at-cap hold may have set the time; the step lasts a normal segment.
            self.time_left[go] = self.time_left[go].uniform_(*self.cfg.resampling_time_range)
        self.vel_command_b[ids] = cmd
        self.vel_command_w[ids] = cmd
        self.is_standing_env[go] = False
        self.is_standing_env[rest] = True
        if rest.numel() > 0:
            lo, hi = (float(v) for v in self.cfg.launch_rest_s)
            self.time_left[rest] = lo + torch.rand(rest.numel(), device=self.device) * (hi - lo)
        self.launch_phase[go] = 2
        self.launch_phase[rest] = 1

    def _apply_turn_lane(self, env_ids: torch.Tensor) -> None:
        """Turn-priority lane (``rel_turn_envs``), after the launch lane. Of
        the moving envs whose |vx| leaves room above the turn limit
        (``max_turn_accel / |vx| < wz cap``), ``rel_turn_envs`` get
        ``|wz| ~ U[max_turn_accel / |vx|, wz cap]`` with a random sign; vx and
        vy keep their draw. ``_apply_speed_coupling`` leaves their yaw alone
        and ``reward_command`` scores forward at the speed that turn allows.
        Standing, heading, world-frame, forward-only and every other lane's
        envs are left out."""
        self.is_turn_env[env_ids] = False
        frac = float(getattr(self.cfg, "rel_turn_envs", 0.0))
        if frac <= 0.0 or env_ids.numel() == 0:
            return
        wz_cap = self._axis_caps()[2][env_ids]
        wz_lim = self._turn_rate_limit(self.vel_command_b[env_ids, 0])
        sel = (torch.rand(env_ids.numel(), device=self.device) < frac) & (wz_lim < wz_cap)
        sel &= self.launch_phase[env_ids] == 0
        for flag in (
            self.is_standing_env, self.is_heading_env, self.is_world_env, self.is_forward_env,
            self.is_probe_env, self.is_lowspeed_env, self.is_sprint_env, self.is_atcap_env,
            self.is_overcap_env, self.is_axis_only_env,
        ):
            sel &= ~flag[env_ids]
        ids = env_ids[sel]
        if ids.numel() == 0:
            return
        lo, hi = wz_lim[sel], wz_cap[sel]
        wz = lo + torch.rand_like(lo) * (hi - lo)
        wz = torch.where(torch.rand_like(wz) < 0.5, -wz, wz)
        self.vel_command_b[ids, 2] = wz
        self.vel_command_w[ids, 2] = wz
        self.is_turn_env[ids] = True

    def _set_settle(self, env_ids: torch.Tensor) -> None:
        """Settle of the new segment: ``band_settle_s + |cmd_xy - v_xy| /
        band_settle_accel``, capped at ``band_settle_max_s`` (v_xy the base's
        body-frame speed now). Read from qpos / qvel: at an episode reset the
        derived velocities still hold the last episode's until the next
        forward()."""
        accel = float(getattr(self.cfg, "band_settle_accel", 0.0))
        if accel <= 0.0 or env_ids.numel() == 0:
            return
        d, idx = self.robot.data.data, self.robot.data.indexing
        quat = d.qpos[env_ids][:, idx.free_joint_q_adr[3:7]]
        v_b = quat_apply_inverse(quat, d.qvel[env_ids][:, idx.free_joint_v_adr[:3]])
        step = torch.norm(self.vel_command_b[env_ids, :2] - v_b[:, :2], dim=1)
        base = float(self.cfg.band_settle_s)
        self.settle_s[env_ids] = torch.clamp(base + step / accel, max=float(self.cfg.band_settle_max_s))

    @property
    def reward_command(self) -> torch.Tensor:
        """``[N, 3]`` twist the velocity rewards score against: the command,
        with
          * an over-cap env's xy replaced by its reference (the command
            clipped to its column's cap); with ``overcap_hold_s``, only
            while its last obstacle contact is under that many seconds old;
          * a turn-priority env's forward capped at ``max_turn_accel / |wz|``;
          * with ``turn_speed_limit = (v0, k)``, every env's forward capped at
            ``max(v0 - k |wz|, 0)`` once ``|wz| > turn_speed_min_wz``.
        Forward caps keep the sign of vx and use the current yaw command, so
        a per-step yaw cap is followed. Yaw is never changed. The command
        itself when all of these are off."""
        overcap = bool(getattr(self.cfg, "overcap_terrains", None))
        turn = float(getattr(self.cfg, "rel_turn_envs", 0.0)) > 0.0
        limit = getattr(self.cfg, "turn_speed_limit", None)
        if not overcap and not turn and limit is None:
            return self.vel_command_b
        xy = self.vel_command_b[:, :2]
        if overcap:
            held = self.is_overcap_env
            hold = getattr(self.cfg, "overcap_hold_s", None)
            if hold is not None:
                held = held & (self.obstacle_age < float(hold))
            xy = torch.where(held.unsqueeze(1), self.overcap_ref_xy, xy)
        if turn or limit is not None:
            vx = xy[:, 0]
            wz = self.vel_command_b[:, 2].abs()
            vmax = torch.full_like(vx, float("inf"))
            if turn:
                vmax = torch.where(self.is_turn_env, float(self.cfg.max_turn_accel) / wz.clamp_min(1e-6), vmax)
            if limit is not None:
                v0, k = (float(v) for v in limit)
                lim = torch.clamp(v0 - k * wz, min=0.0)
                vmax = torch.where(wz > float(self.cfg.turn_speed_min_wz), torch.minimum(vmax, lim), vmax)
            xy = torch.stack([torch.sign(vx) * torch.minimum(vx.abs(), vmax), xy[:, 1]], dim=1)
        return torch.cat([xy, self.vel_command_b[:, 2:]], dim=1)

    def _set_overcap_reference(self, env_ids: torch.Tensor) -> None:
        """Reference xy of the over-cap envs among ``env_ids``: forward clipped
        to the column's cap, then ``||xy||`` to the column's
        ``terrain_speed_caps`` entry, i.e. what the env would have been
        commanded outside the lane. Fixed until the next resample."""
        ids = env_ids[self.is_overcap_env[env_ids]]
        if ids.numel() == 0:
            return
        xy = self.vel_command_b[ids, :2].clone()
        col_cap = self._env_column_cap_x()
        if col_cap is not None:
            xy[:, 0] = torch.minimum(xy[:, 0], col_cap[ids])
        table = self._terrain_cap_table()
        if table is not None:
            cap = table[self._env.scene.terrain.terrain_types[ids].long(), 0]
            mag = torch.linalg.norm(xy, dim=1)
            xy = xy * torch.where(mag > cap, cap / mag.clamp_min(1e-6), torch.ones_like(mag)).unsqueeze(1)
        self.overcap_ref_xy[ids] = xy

    def _turn_rate_limit(self, vx: torch.Tensor) -> torch.Tensor | None:
        """``max_turn_accel / |vx|`` (None when unset): the yaw rate whose
        centripetal acceleration ``|vx * wz|`` stays within the cap."""
        a = getattr(self.cfg, "max_turn_accel", None)
        if a is None:
            return None
        return float(a) / vx.abs().clamp_min(1e-6)

    def _apply_speed_coupling(self, env_ids: torch.Tensor) -> None:
        """Shrink lateral and yaw commands as the forward command grows.

        * ``lateral_fade_speed``: ``|vy| <= y_cap * (1 - (1 - min_frac) *
          clip(|vx| / fade_speed, 0, 1))``. Fixed-axis wheels cannot roll
          sideways, so lateral motion is stepped, which is slow.
        * ``max_turn_accel``: ``|wz| <= max_turn_accel / |vx|``, except
          turn-priority envs (``rel_turn_envs``).

        Pure-turn / pure-sidestep envs have ``vx = 0`` and keep their full
        range. Applied to ``vel_command_w`` with the same limits, which is
        exact for body-frame envs only (world-frame envs keep a rotated y).
        """
        if env_ids.numel() == 0:
            return
        fade = getattr(self.cfg, "lateral_fade_speed", None)
        wz_lim = self._turn_rate_limit(self.vel_command_b[env_ids, 0])
        if fade is None and wz_lim is None:
            return
        vx = self.vel_command_b[env_ids, 0].abs()
        if fade is not None:
            y_cap = float(self.cfg.ranges.lin_vel_y[1])
            keep = float(getattr(self.cfg, "lateral_fade_min_frac", 0.0))
            lim = y_cap * (1.0 - (1.0 - keep) * torch.clamp(vx / float(fade), 0.0, 1.0))
            vy = torch.clamp(self.vel_command_b[env_ids, 1], -lim, lim)
            self.vel_command_b[env_ids, 1] = vy
            self.vel_command_w[env_ids, 1] = vy
        if wz_lim is not None:
            wz = self.vel_command_b[env_ids, 2]
            wz = torch.where(self.is_turn_env[env_ids], wz, torch.clamp(wz, -wz_lim, wz_lim))
            self.vel_command_b[env_ids, 2] = wz
            self.vel_command_w[env_ids, 2] = wz

    def _terrain_cap_table(self) -> torch.Tensor | None:
        """Per-column ``||cmd_xy||`` cap (inf = none), or None when unused.

        Resolved lazily: the terrain exists only after the scene is built.
        Columns are the generator's sub-terrains in order, which holds only in
        curriculum mode (one column per sub-terrain), so play/eval (random
        tiles) is left uncapped.
        """
        caps = getattr(self.cfg, "terrain_speed_caps", None) or {}
        ycaps = getattr(self.cfg, "terrain_yaw_caps", None) or {}
        if not caps and not ycaps:
            return None
        if getattr(self, "_cap_table", None) is not None:
            return self._cap_table
        terrain = getattr(self._env.scene, "terrain", None)
        gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
        if terrain is None or gen is None or not gen.curriculum:
            return None
        names = list(gen.sub_terrains.keys())
        unknown = sorted((set(caps) | set(ycaps)) - set(names))
        if unknown:
            raise ValueError(f"terrain caps names {unknown} not in sub_terrains {names}")
        table = torch.full((len(names), 2), float("inf"), device=self.device)
        for name, cap in caps.items():
            table[names.index(name), 0] = float(cap)
        for name, cap in ycaps.items():
            table[names.index(name), 1] = float(cap)
        self._cap_table = table
        return table

    def _apply_terrain_speed_caps(self, env_ids: torch.Tensor) -> None:
        """Scale ``cmd_xy`` down to the env's terrain-column cap (yaw untouched).

        A 4 m/s command into an 11 cm staircase can never meet the terrain
        promotion's 90%-of-commanded-displacement bar, so without this the
        stairs column would hold its envs at level 0 forever.
        """
        table = self._terrain_cap_table()
        if table is None or env_ids.numel() == 0:
            return
        cols = self._env.scene.terrain.terrain_types[env_ids].long()
        cap = table[cols, 0]
        ycap = table[cols, 1]
        wz = self.vel_command_b[env_ids, 2]
        self.vel_command_b[env_ids, 2] = torch.clamp(wz, -ycap, ycap)
        self.vel_command_w[env_ids, 2] = self.vel_command_b[env_ids, 2]
        xy = self.vel_command_b[env_ids, :2]
        mag = torch.linalg.norm(xy, dim=1)
        scale = torch.where(mag > cap, cap / mag.clamp_min(1e-6), torch.ones_like(mag))
        # Over-cap envs keep their command; their reference gets the cap.
        scale = torch.where(self.is_overcap_env[env_ids], torch.ones_like(scale), scale)
        self.vel_command_b[env_ids, :2] = xy * scale.unsqueeze(1)
        # World-frame envs rebuild the body command from vel_command_w every
        # step; a rotation keeps the norm, so the same factor applies.
        self.vel_command_w[env_ids, :2] *= scale.unsqueeze(1)

    def _update_obstacle_age(self) -> None:
        """Obstacle hold (``overcap_hold_s``): restart an over-cap env's
        ``obstacle_age`` on a step with an obstacle contact at any substep: a
        wheel pushed mostly sideways (horizontal terrain force above
        ``obstacle_force`` N and above the vertical part: a block face or
        edge), or a hip / thigh / calf on the ground (``obstacle_leg_sensor``).
        Runs after the step's rewards, so the reference follows one step
        late."""
        hold = getattr(self.cfg, "overcap_hold_s", None)
        if hold is None:
            return
        thr = float(self.cfg.obstacle_force)
        fw = self._env.scene[self.cfg.obstacle_wheel_sensor].data.force_history  # [B, W, H, 3] world
        assert fw is not None, "overcap_hold_s: the wheel sensor needs history_length > 0"
        f_h = torch.norm(fw[..., :2], dim=-1)
        hit = ((f_h > thr) & (f_h > fw[..., 2].abs())).flatten(1).any(dim=1)
        if self.cfg.obstacle_leg_sensor:
            fl = self._env.scene[self.cfg.obstacle_leg_sensor].data.force_history
            assert fl is not None, "overcap_hold_s: the leg sensor needs history_length > 0"
            hit |= (torch.norm(fl, dim=-1) > thr).flatten(1).any(dim=1)
        hit &= self.is_overcap_env
        self.metrics["obst_hits"] += (hit & (self.obstacle_age >= float(hold))).float()
        self.obstacle_age = torch.where(hit, torch.zeros_like(self.obstacle_age), self.obstacle_age + self._env.step_dt)

    def _update_command(self) -> None:
        super()._update_command()
        self._update_obstacle_age()
        # Heading envs rewrite the yaw command every step (clipped to the cfg
        # range only), so the turn-rate limit and the per-column yaw cap must
        # be re-applied here.
        if self.is_heading_env.any():
            ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
            wz_lim = self._turn_rate_limit(self.vel_command_b[ids, 0])
            if wz_lim is not None:
                self.vel_command_b[ids, 2] = torch.clamp(
                    self.vel_command_b[ids, 2], -wz_lim, wz_lim
                )
        table = self._terrain_cap_table()
        if table is None:
            return
        ycap = table[self._env.scene.terrain.terrain_types.long(), 1]
        if torch.isfinite(ycap).any():
            self.vel_command_b[:, 2] = torch.clamp(self.vel_command_b[:, 2], -ycap, ycap)

    def _sprint_fracs(self, env_ids: torch.Tensor) -> torch.Tensor | None:
        """``[len(env_ids)]`` sprint-lane probability from each env's terrain
        column (``cfg.sprint_terrains``), or None when the lane is off.

        Columns are the generator's sub-terrains in order (curriculum mode
        only), so play/eval never sprints.
        """
        return self._column_fracs(env_ids, "sprint_terrains")

    def _column_fracs(self, env_ids: torch.Tensor, cfg_field: str) -> torch.Tensor | None:
        """``[len(env_ids)]`` lane probability from each env's terrain column,
        read from the ``{sub_terrain name: fraction}`` cfg field ``cfg_field``;
        None when the field is empty or outside curriculum mode."""
        fracs = getattr(self.cfg, cfg_field, None) or {}
        if not fracs:
            return None
        tables = self.__dict__.setdefault("_column_frac_tables", {})
        if cfg_field not in tables:
            gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
            if gen is None or not gen.curriculum:
                return None
            names = list(gen.sub_terrains.keys())
            unknown = sorted(set(fracs) - set(names))
            if unknown:
                raise ValueError(f"{cfg_field} {unknown} not in sub_terrains {names}")
            table = torch.zeros(len(names), device=self.device)
            for name, frac in fracs.items():
                table[names.index(name)] = float(frac)
            tables[cfg_field] = table
        cols = self._env.scene.terrain.terrain_types[env_ids].long()
        return tables[cfg_field][cols]

    def _resample_lanes(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        self._resample_column_x(env_ids)
        self._apply_command_modes(env_ids)
        self.time_since_resample[env_ids] = 0.0
        if env_ids.numel() == 0:
            return
        caps = self._axis_caps()
        n = env_ids.numel()

        # ---- sprint lane ----
        # The cap only rises as fast as the fleet tracks it, and rolling stops
        # tracking near the rolling limit, so commands past it would otherwise
        # come only from the probe lane. This lane commands a per-column share
        # of envs straight ahead at a speed uniform on ``sprint_range``,
        # independent of the cap. Disjoint from every other lane; never
        # certifies.
        self.is_sprint_env[env_ids] = False
        sp_frac = self._sprint_fracs(env_ids)
        if sp_frac is not None:
            sel = torch.rand(n, device=self.device) < sp_frac
            sel &= ~self.is_standing_env[env_ids] & ~self.is_heading_env[env_ids]
            ids = env_ids[sel]
            if ids.numel() > 0:
                lo, hi = (float(v) for v in self.cfg.sprint_range)
                cmd = torch.zeros(ids.numel(), 3, device=self.device)
                cmd[:, 0] = lo + torch.rand(ids.numel(), device=self.device) * (hi - lo)
                self.vel_command_b[ids] = cmd
                self.vel_command_w[ids] = cmd
                self.is_sprint_env[ids] = True

        # ---- over-cap lane ----
        # On a rough column the policy is otherwise only ever commanded up to
        # that column's cap, so it never learns to hold a terrain's speed under
        # a faster command (flat cruise into uneven ground). A per-column share
        # of non-standing envs is commanded forward uniformly on [column cap,
        # top cap]; y and yaw keep their sampled values. Rewards score them
        # against the command clipped to the column's cap
        # (``_set_overcap_reference``). Disjoint from every other lane; never
        # certifies.
        self.is_overcap_env[env_ids] = False
        oc_frac = self._column_fracs(env_ids, "overcap_terrains")
        if oc_frac is not None:
            sel = torch.rand(n, device=self.device) < oc_frac
            sel &= ~self.is_standing_env[env_ids] & ~self.is_sprint_env[env_ids]
            ids = env_ids[sel]
            if ids.numel() > 0:
                lo = caps[0][ids]
                hi = torch.clamp(torch.full_like(lo, float(self.cfg.ranges.lin_vel_x[1])), min=lo)
                self.vel_command_b[ids, 0] = lo + torch.rand_like(lo) * (hi - lo)
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_overcap_env[ids] = True

        # ---- at-cap lane ----
        # Uniform sampling on (-x_reverse_abs, +cap_x) barely reaches the forward
        # edge the promotion gate certifies: at cap 5 with reverse 2 only ~7% of
        # samples land above 0.9*cap. This lane pins a fixed share of
        # non-standing envs to +cap_x each resample. Forward x only (the reverse
        # edge is fixed at -x_reverse_abs and does not ramp); y and yaw keep
        # their sampled values. These envs DO certify (unlike probe envs): they
        # sit inside the high band. ``atcap_band_frac`` widens the lane from the
        # cap point to uniform on [(1-f)*cap_x, cap_x] so the policy cannot learn
        # a point solution with a hole just beneath it; f=0 pins the cap exactly.
        self.is_atcap_env[env_ids] = False
        cap_frac = float(getattr(self.cfg, "rel_atcap_envs", 0.0))
        if cap_frac > 0.0:
            sel = (
                torch.rand(n, device=self.device) <= cap_frac
            ) & ~self.is_standing_env[env_ids]
            sel &= ~self.is_sprint_env[env_ids] & ~self.is_overcap_env[env_ids]  # lanes are disjoint
            ids = env_ids[sel]
            if ids.numel() > 0:
                cap_ids = caps[0][ids]
                band = float(getattr(self.cfg, "atcap_band_frac", 0.0))
                if band > 0.0:
                    u = torch.rand_like(cap_ids)
                    self.vel_command_b[ids, 0] = cap_ids * (1.0 - band * u)
                else:
                    self.vel_command_b[ids, 0] = cap_ids
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_atcap_env[ids] = True
                if getattr(self.cfg, "atcap_hold", False):
                    # Held to the episode's end: the reset resamples it.
                    self.time_left[ids] = self._env.max_episode_length_s + 1.0

        # ---- low-speed lane ----
        # Commands are uniform on [-cap, cap], so the slow band THINS OUT as the
        # curriculum widens: |cmd_x| < 0.5 is 50% of samples at cap 1.0, 12% at
        # cap 4.1, 5.7% at cap 7. This lane holds a fixed share of envs in the
        # slow band regardless of cap, rescaling the xy MAGNITUDE only (direction
        # preserved), so the forward-only and heading lanes keep their contracts.
        self.is_lowspeed_env[env_ids] = False
        lo_frac = float(getattr(self.cfg, "rel_lowspeed_envs", 0.0))
        if lo_frac > 0.0:
            sel = (torch.rand(n, device=self.device) <= lo_frac) & ~self.is_standing_env[
                env_ids
            ]
            sel &= ~self.is_atcap_env[env_ids] & ~self.is_sprint_env[env_ids]
            sel &= ~self.is_overcap_env[env_ids]
            ids = env_ids[sel]
            if ids.numel() > 0:
                xy = self.vel_command_b[ids, :2]
                cur = torch.norm(xy, dim=1, keepdim=True).clamp(min=1e-3)
                lo, hi = self.cfg.lowspeed_range
                tgt = lo + torch.rand_like(cur) * (hi - lo)
                self.vel_command_b[ids, :2] = xy / cur * tgt
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_lowspeed_env[ids] = True

        # ---- axis-only lane ----
        # Pure lateral or pure yaw commands. Mixed with a forward command, y and
        # yaw are cheap to ignore (p2_run1-3 never turned or stepped sideways);
        # a segment that asks ONLY for a turn or a sidestep makes that axis the
        # whole reward. Non-heading envs only (heading envs' yaw is overwritten
        # by the heading controller every step). Disjoint from the other lanes.
        self.is_axis_only_env[env_ids] = False
        ax_frac = float(getattr(self.cfg, "rel_axis_only_envs", 0.0))
        if ax_frac > 0.0:
            sel = (torch.rand(n, device=self.device) <= ax_frac)
            sel &= ~self.is_standing_env[env_ids] & ~self.is_heading_env[env_ids]
            sel &= ~self.is_forward_env[env_ids]  # forward-only envs keep y = yaw = 0
            sel &= ~self.is_atcap_env[env_ids] & ~self.is_lowspeed_env[env_ids]
            sel &= ~self.is_sprint_env[env_ids] & ~self.is_overcap_env[env_ids]
            ids = env_ids[sel]
            if ids.numel() > 0:
                m = ids.numel()
                use_yaw = torch.rand(m, device=self.device) < 0.5
                lo_f = float(getattr(self.cfg, "axis_only_min_frac", 0.4))
                cap_sel = torch.where(use_yaw, caps[2][ids], caps[1][ids])
                mag = cap_sel * (lo_f + torch.rand(m, device=self.device) * (1.0 - lo_f))
                sign = torch.where(torch.rand(m, device=self.device) < 0.5, -1.0, 1.0)
                cmd = torch.zeros(m, 3, device=self.device)
                cmd[:, 2] = torch.where(use_yaw, sign * mag, 0.0)
                cmd[:, 1] = torch.where(use_yaw, 0.0, sign * mag)
                self.vel_command_b[ids] = cmd
                self.vel_command_w[ids] = cmd
                self.is_axis_only_env[ids] = True

        # ---- probe lane ----
        self.is_probe_env[env_ids] = False
        frac = float(getattr(self.cfg, "rel_probe_envs", 0.0))
        if frac <= 0.0:
            return
        sel = torch.rand(n, device=self.device) <= frac
        sel &= ~self.is_standing_env[env_ids]
        sel &= ~self.is_lowspeed_env[env_ids]   # every lane is disjoint
        sel &= ~self.is_atcap_env[env_ids]
        sel &= ~self.is_axis_only_env[env_ids]
        sel &= ~self.is_sprint_env[env_ids]
        # Columns with an over-cap lane get no probes: it is their probe.
        if oc_frac is not None:
            sel &= oc_frac <= 0.0
        axis = torch.randint(0, 3, (n,), device=self.device)
        # Forward-only envs zero y and yaw, so only an x probe survives them.
        sel &= ~(self.is_forward_env[env_ids] & (axis != 0))
        # Heading envs' yaw command is overwritten every step by the heading
        # controller, so a yaw probe there is discarded.
        sel &= ~(self.is_heading_env[env_ids] & (axis == 2))
        ids, ax = env_ids[sel], axis[sel]
        if ids.numel() == 0:
            return
        cap_sel = torch.stack([c[ids] for c in caps], dim=1).gather(
            1, ax.unsqueeze(1)
        ).squeeze(1)
        hi = torch.minimum(
            float(self.cfg.probe_gain) * cap_sel, cap_sel + float(self.cfg.probe_abs)
        )
        lo = torch.minimum(cap_sel, hi)
        mag = lo + torch.rand_like(lo) * (hi - lo)
        # keep the forward lane's positive-x contract
        neg = (torch.rand_like(mag) < 0.5) & ~(self.is_forward_env[ids] & (ax == 0))
        mag = torch.where(neg, -mag, mag)
        self.vel_command_b[ids] = self.vel_command_b[ids].scatter(
            1, ax.unsqueeze(1), mag.unsqueeze(1)
        )
        self.vel_command_w[ids] = self.vel_command_b[ids]
        self.is_probe_env[ids] = True
        self.probe_axis[ids] = ax

    def _update_metrics(self) -> None:
        super()._update_metrics()
        yaw = self.robot.data.heading_w
        c, s = torch.cos(yaw), torch.sin(yaw)
        # The row exam's expected displacement: over-cap envs at their reference.
        ref = self.reward_command
        vx, vy = ref[:, 0], ref[:, 1]
        dt = self._env.step_dt
        self.metrics["expected_net_dx"] += (c * vx - s * vy) * dt
        self.metrics["expected_net_dy"] += (s * vx + c * vy) * dt
        # moving-only 2-D error (fleet health signal, not a gate)
        v_xy = self.robot.data.root_link_lin_vel_b[:, :2]
        cmd_xy = self.vel_command_b[:, :2]
        err = torch.norm(cmd_xy - v_xy, dim=1)
        moving = torch.norm(cmd_xy, dim=1) > 0.1
        zero = torch.zeros_like(err)
        self.metrics["moving_err_sum"] += torch.where(moving, err, zero)
        self.metrics["moving_cnt"] += moving.float()
        # Per-axis band accumulation. The 0.5 floor keeps the band away from
        # near-zero commands, where a relative error is meaningless. Probe envs
        # are excluded everywhere: they are commanded beyond their cap, so
        # scoring them would keep the gate shut.
        cap_x, cap_y, cap_yaw = self._axis_caps()
        self.time_since_resample += dt
        self.metrics["sprint_v_sum"] += torch.where(self.is_sprint_env, v_xy[:, 0], zero)
        self.metrics["sprint_cnt"] += self.is_sprint_env.float()
        if float(getattr(self.cfg, "rel_launch_envs", 0.0)) > 0.0:
            t = float(self.cfg.launch_score_s)
            due = (self.launch_phase == 2) & (self.time_since_resample >= t) & (self.time_since_resample - dt < t)
            cmd_x = self.vel_command_b[:, 0].clamp_min(1e-3)
            self.metrics["launch_frac_sum"] += torch.where(due, v_xy[:, 0] / cmd_x, zero)
            self.metrics["launch_stall"] += (due & (v_xy[:, 0] < 0.3 * cmd_x)).float()
            self.metrics["launch_n"] += due.float()
        if float(getattr(self.cfg, "rel_turn_envs", 0.0)) > 0.0:
            # Turn-priority envs after the settle: measured / commanded yaw
            # rate and v_x / the reference forward speed.
            due = self.is_turn_env & (self.time_since_resample >= self.settle_s)
            wz_cmd = self.vel_command_b[:, 2]
            wz = self.robot.data.root_link_ang_vel_b[:, 2]
            self.metrics["turn_wz_frac_sum"] += torch.where(due, wz / torch.where(wz_cmd.abs() < 1e-3, 1e-3, wz_cmd), zero)
            vx_ref = self.reward_command[:, 0]
            vx_ref = torch.where(vx_ref.abs() < 1e-3, torch.full_like(vx_ref, 1e-3), vx_ref)
            self.metrics["turn_vx_frac_sum"] += torch.where(due, v_xy[:, 0] / vx_ref, zero)
            self.metrics["turn_n"] += due.float()
        hold = getattr(self.cfg, "overcap_hold_s", None)
        if hold is not None:
            # Over-cap envs inside an obstacle hold: v_x / the reference forward.
            held = self.is_overcap_env & (self.obstacle_age < float(hold))
            vx_ref = ref[:, 0]
            vx_ref = torch.where(vx_ref.abs() < 1e-3, torch.full_like(vx_ref, 1e-3), vx_ref)
            self.metrics["obst_v_frac_sum"] += torch.where(held, v_xy[:, 0] / vx_ref, zero)
            self.metrics["obst_n"] += held.float()
        off_cap =self.is_probe_env | self.is_sprint_env | self.is_overcap_env | self.is_turn_env
        certifies = ~off_cap & (self.time_since_resample >= self.settle_s)
        # ``band_*_seen`` ignores the settle; standing envs are excluded
        # explicitly because right after a reset their sampled command is
        # zeroed only by the next _update_command.
        commanded = ~off_cap & ~self.is_standing_env
        # Forward is judged against the reference: the command itself for every
        # certifying env unless ``turn_speed_limit`` lowers it under a turn.
        for name, cmd_a, v_a, cap_a, ok in (
            ("x", ref[:, 0], v_xy[:, 0], cap_x, certifies),
            ("y", self.vel_command_b[:, 1], v_xy[:, 1], cap_y, certifies),
            (
                "yaw",
                self.vel_command_b[:, 2],
                self.robot.data.root_link_ang_vel_b[:, 2],
                cap_yaw,
                # DIRECT-yaw envs only: a heading-controlled env's yaw command is
                # a closed-loop chase of a decaying heading error and enters the
                # yaw band only during the swing transient. Mixing it in pinned
                # rel_err_ema_yaw at 0.365, never near the 0.25 bar, freezing
                # cap_yaw at its floor.
                certifies & ~self.is_heading_env,
            ),
        ):
            err_a = (cmd_a - v_a).abs()
            mag_a = cmd_a.abs()
            # High-band threshold: 0.75*cap, floored at 0.5 so relative error
            # stays meaningful, CAPPED at 0.9*cap so the band stays reachable.
            # Without the ceiling an axis with cap <= 0.5 (e.g. cap_y at its 0.5
            # floor) has a threshold at or above its own cap: the band is never
            # entered, band_exposure pins at 0, and the cap never takes its exam.
            thr_a = torch.minimum(
                torch.clamp(0.75 * cap_a, min=0.5), 0.9 * cap_a
            )
            in_hi = mag_a > thr_a
            hi = in_hi & ok
            seen_ok = commanded & ~self.is_heading_env if name == "yaw" else commanded
            self.metrics[f"band_{name}_seen"] += (in_hi & seen_ok).float()
            # LOW band: slow but genuinely moving. The floor keeps out near-zero
            # commands; the ceiling keeps it disjoint from the high band at any cap.
            lo = (
                (mag_a > self.cfg.low_band_floor)
                & (mag_a < self.cfg.low_band_ceil)
                & ok
            )
            # MID band: below the high band, at or above the low band's ceiling.
            mid = ~in_hi & (mag_a >= self.cfg.low_band_ceil) & ok
            for tag, sel in (("band", hi), ("lo", lo), ("mid", mid)):
                self.metrics[f"{tag}_{name}_err"] += torch.where(sel, err_a, zero)
                self.metrics[f"{tag}_{name}_mag"] += torch.where(sel, mag_a, zero)
                self.metrics[f"{tag}_{name}_cnt"] += sel.float()


@dataclass(kw_only=True)
class XTerraVelocityCommandCfg(UniformVelocityCommandCfg):
    """``UniformVelocityCommandCfg`` bound to :class:`XTerraVelocityCommand`."""

    rel_probe_envs: float = 0.0
    """Fraction of non-standing envs commanded ABOVE their cap on one axis.

    Probe envs train but never certify (excluded from every band accumulator).
    0.0 disables the lane.
    """
    probe_gain: float = 1.2
    """Multiplicative reach of a probe command over the env's own cap."""
    probe_abs: float = 0.5
    """Absolute reach (m/s or rad/s) of a probe over the cap. The tighter of
    ``probe_gain*cap`` and ``cap+probe_abs`` wins, and the axis max clips both."""

    sprint_terrains: dict[str, float] = field(default_factory=dict)
    """``{sub_terrain name: fraction}`` of each column's non-standing,
    non-heading envs commanded straight ahead (y = yaw = 0) at a speed uniform
    on ``sprint_range``, whatever the cap. They train but never certify.
    Curriculum mode only; empty (default) disables the lane."""
    sprint_range: tuple[float, float] = (3.5, 5.5)
    """Forward command range [m/s] of the sprint lane."""

    overcap_terrains: dict[str, float] = field(default_factory=dict)
    """``{sub_terrain name: fraction}`` of each column's non-standing envs
    commanded forward uniformly on [column cap, top cap] (the over-cap lane):
    the actor sees the command, the velocity rewards and the row exam score
    against it clipped to the column's cap (``reward_command``), so the policy
    learns to hold a rough terrain's speed under a faster command. They never
    certify, and their columns get no probes. Curriculum mode only; empty
    (default) disables the lane."""
    overcap_hold_s: float | None = None
    """Obstacle hold [s]: an over-cap env is scored at its column's cap only
    until this long after its last obstacle contact (a wheel pushed mostly
    sideways, or a leg on the ground), and at its command otherwise; so a
    blind policy is paid to slow down once it feels an obstacle. Logged:
    obst_hits (holds started), obst_v_frac_sum / obst_n (v_x over the
    reference while held). None (default): the cap for the whole segment."""
    obstacle_wheel_sensor: str = "wheels_ground_contact"
    """Wheel-terrain contact sensor for ``overcap_hold_s`` (netforce, world
    frame, with a force history)."""
    obstacle_leg_sensor: str | None = "leg_terrain_contact"
    """Leg-terrain contact sensor for ``overcap_hold_s``; None: wheels only."""
    obstacle_force: float = 10.0
    """Contact force [N] that counts as an obstacle contact."""

    rel_atcap_envs: float = 0.0
    """Fraction of non-standing envs pinned to the TOP of the forward envelope
    each resample — ``+cap_x``, or the top ``atcap_band_frac`` slice of it.

    x only (the reverse edge does not ramp); y and yaw keep their sampled
    values. Unlike the probe lane these envs DO certify. 0.0 disables the lane."""
    atcap_band_frac: float = 0.0
    """Width of the at-cap lane as a FRACTION of ``cap_x``, sampled uniformly on
    ``[(1 - f) * cap_x, cap_x]``. 0.0 pins every lane env to the cap exactly.

    Every lane env still certifies at every ``f``: the band floor
    ``(1-f)*cap_x`` stays inside the high band ``|cmd_x| > max(0.75*cap_x, 0.5)``
    for any ``f <= 0.25``."""
    atcap_hold: bool = False
    """An at-cap lane command lasts until the episode ends instead of
    ``resampling_time_range``, so the speed judge scores steady running at
    the cap. Other lanes resample as usual."""

    rel_lowspeed_envs: float = 0.0
    """Fraction of non-standing envs held in the SLOW band regardless of cap
    (the band thins out as the envelope widens). 0.0 disables the lane."""
    lowspeed_range: tuple[float, float] = (0.15, 0.5)
    """Commanded ``||cmd_xy||`` range for the low-speed lane (m/s)."""
    low_band_floor: float = 0.15
    """Lower edge of the LOW measurement band (below this a relative error is
    meaningless)."""
    low_band_ceil: float = 0.5
    """Upper edge of the LOW band [m/s] -- ABSOLUTE, not a fraction of the cap.
    Disjoint from the high band at every cap because that band carries its own
    0.5 absolute floor (``max(0.75*cap, 0.5)``)."""
    band_settle_s: float = 0.0
    """Seconds after each twist resample that the band/lo accumulators ignore,
    so the speed gate scores steady-state tracking rather than the transient
    of chasing a new command. 0.0 (phase1) scores every step. With
    ``band_settle_accel`` set, the fixed part of a per-segment settle."""
    band_settle_accel: float = 0.0
    """m/s^2. > 0: each segment's settle is ``band_settle_s + |cmd_xy - v_xy| /
    band_settle_accel`` (v_xy the base's body-frame speed at the resample),
    capped at ``band_settle_max_s``, so small speed steps are scored sooner
    than launches. 0.0 = a fixed ``band_settle_s``."""
    band_settle_max_s: float = 0.0
    """Cap on the per-segment settle (s); must exceed ``band_settle_s`` when
    ``band_settle_accel`` > 0."""

    rel_axis_only_envs: float = 0.0
    """Fraction of non-standing, non-heading envs given a PURE lateral or PURE
    yaw command each resample (50/50), magnitude uniform on
    ``[axis_only_min_frac * cap, cap]`` with random sign. 0.0 disables."""
    axis_only_min_frac: float = 0.4
    rel_launch_envs: float = 0.0
    """Chance per resample that an env starts a LAUNCH: a rest (zero command,
    a standing env, for ``launch_rest_s``), then at its next resample a
    straight forward step to ``[(1 - launch_band_frac) * cap_x, cap_x]``,
    y = yaw = 0, for a normal segment. Both segments leave every other lane;
    the step certifies like an at-cap command. Mostly a step from a settled
    stance, which the uniform draw rarely gives (standing, then a command
    near the cap). 0.0 disables."""
    launch_rest_s: tuple[float, float] = (2.0, 4.0)
    """Rest before a launch step [s], uniform."""
    launch_band_frac: float = 0.2
    """Launch step on ``[(1 - f) * cap_x, cap_x]``; at most 0.25, so it stays in
    the high band."""
    launch_score_s: float = 3.0
    """When into a launch step its v_x / cmd_x is logged [s]."""
    command_mode_shares: dict[str, float] = field(default_factory=dict)
    """``{mode: share}`` over ``x`` (vx only), ``x_yaw`` (vx + yaw), ``x_y``
    (vx + lateral) and ``all`` (vx + lateral + yaw), normalised. Each resample
    an env draws one mode and the axes it does not use are zeroed, before the
    lanes (axis-only and sprint still overwrite the whole command). Empty
    (default) keeps every axis as sampled."""
    terrain_speed_caps: dict[str, float] = field(default_factory=dict)
    """``{sub_terrain name: max ||cmd_xy||}``, applied after every lane in
    curriculum mode. Empty (default) caps nothing."""
    terrain_yaw_caps: dict[str, float] = field(default_factory=dict)
    """``{sub_terrain name: max |wz|}`` [rad/s], same mechanism."""
    max_turn_accel: float | None = None
    """Cap on the commanded centripetal acceleration ``|vx * wz|`` [m/s^2]:
    ``|wz| <= max_turn_accel / |vx|``, applied after every lane and, for
    heading envs, every step. None (default) leaves yaw uncoupled."""
    rel_turn_envs: float = 0.0
    """Chance per resample that a moving env with room above the turn limit
    (``max_turn_accel / |vx|`` below the yaw cap) gets a TURN-PRIORITY
    command: ``|wz|`` uniform from that limit to the yaw cap, random sign,
    vx and vy as drawn. The actor sees it; the velocity rewards and the row
    exam score forward at ``sign(vx) min(|vx|, max_turn_accel / |wz|)``, so
    the best return turns at the commanded rate and gives up speed. Never
    certifies. Needs ``max_turn_accel``. Logged: turn_wz_frac_sum / turn_n
    (measured / commanded yaw rate), turn_vx_frac_sum / turn_n (v_x over the
    reference). 0.0 disables."""
    turn_speed_limit: tuple[float, float] | None = None
    """``(v0, k)``: every env's forward is scored (velocity rewards, row exam,
    speed-cap judge) at ``sign(vx) min(|vx|, max(v0 - k |wz|, 0))`` once
    ``|wz| > turn_speed_min_wz``, so a turn is tracked and forward speed
    given up. The actor still sees the command. None (default) disables."""
    turn_speed_min_wz: float = 0.05
    """|wz| [rad/s] at or below which ``turn_speed_limit`` leaves forward
    alone (a near-zero yaw command)."""
    lateral_fade_speed: float | None = None
    """``|vx|`` [m/s] at which the lateral cap has faded to
    ``lateral_fade_min_frac * lin_vel_y[1]`` (linear from the full cap at
    ``vx = 0``). None (default) leaves lateral uncoupled."""
    lateral_fade_min_frac: float = 0.0
    """Fraction of the lateral cap left at and above ``lateral_fade_speed``."""

    def build(self, env: ManagerBasedRlEnv) -> XTerraVelocityCommand:
        return XTerraVelocityCommand(self, env)


def upgrade_twist_command_cfg(env_cfg) -> None:
    """Swap an inherited ``UniformVelocityCommandCfg`` twist term for the XTerra
    subclass IN PLACE, preserving every configured field. The subclass's own
    fields (the probe lane) keep their defaults. Idempotent."""
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    if isinstance(old, XTerraVelocityCommandCfg):
        return
    env_cfg.commands["twist"] = XTerraVelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in _dc.fields(old)}
    )
