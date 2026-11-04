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
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)

from xterra_loco.curriculum import (
    ATCAP_ERR_KEY,
    ATCAP_STEPS_KEY,
    ATCAP_YAW_KEY,
    CMD_DIST_KEY,
    PROGRESS_KEY,
    accumulate_progress,
    tag_command_cap,
    tag_episode_start,
)

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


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
        for _a in ("x", "y", "yaw"):
            for _b in ("band", "lo"):
                self.metrics[f"{_b}_{_a}_err"] = z()
                self.metrics[f"{_b}_{_a}_mag"] = z()
                self.metrics[f"{_b}_{_a}_cnt"] = z()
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
        self.is_atcap_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.probe_axis = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        # Tracking speed curriculum (xterra_loco/curriculum), opt-in. True only
        # while CommandTerm.reset is resampling, i.e. at an episode start.
        self._episode_reset = False
        if getattr(cfg, "track_episodes", False):
            self.metrics[PROGRESS_KEY] = z()
            self.metrics[CMD_DIST_KEY] = z()
        if getattr(cfg, "track_atcap_err", False):
            self.metrics[ATCAP_ERR_KEY] = z()
            self.metrics[ATCAP_STEPS_KEY] = z()
        if getattr(cfg, "track_atcap_yaw", False):
            if not getattr(cfg, "track_atcap_err", False):
                raise ValueError("XTerraVelocityCommand: track_atcap_yaw requires track_atcap_err.")
            self.metrics[ATCAP_YAW_KEY] = z()
        if getattr(cfg, "track_yaw_stats", False):
            for k in YAW_STAT_KEYS:
                self.metrics[k] = z()
        # Yaw lanes / ramp (opt-in, V2-Yaw). Disjoint from every other lane.
        b = lambda: torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # noqa: E731
        self.is_turn_speed_env = b()
        self.is_turn_place_env = b()
        self.is_straight_env = b()
        self.is_yaw_ramp_env = b()
        self.yaw_target = z()
        self.yaw_applied = z()
        if getattr(cfg, "hold_atcap_episode", False) and not getattr(
            cfg, "track_episodes", False
        ):
            raise ValueError(
                "XTerraVelocityCommand: hold_atcap_episode requires track_episodes."
            )
        if float(getattr(cfg, "rel_probe_envs", 0.0)) > 0.0 and cfg.init_velocity_prob:
            # Desync: the probe (and the per-env rescale) rewrite vel_command_b
            # after super()._resample_command seeded the root velocity in sim.
            raise ValueError(
                "XTerraVelocityCommand: rel_probe_envs and init_velocity_prob "
                "cannot both be enabled."
            )
        if float(getattr(cfg, "rel_atcap_envs", 0.0)) > 0.0 and cfg.init_velocity_prob:
            # Same desync: the at-cap lane rewrites vel_command_b after super()
            # seeded the root velocity from the pre-pin command.
            raise ValueError(
                "XTerraVelocityCommand: rel_atcap_envs and init_velocity_prob "
                "cannot both be enabled."
            )

    def _axis_caps(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The current per-axis command ceiling, broadcast to ``[num_envs]``.

        One ceiling for the whole fleet: the curriculum (``commands_vel``)
        widens ``cfg.ranges`` on a step schedule.
        """
        rng = self.cfg.ranges
        one = torch.ones(self.num_envs, device=self.device)
        return (
            one * float(rng.lin_vel_x[1]),
            one * float(rng.lin_vel_y[1]),
            one * float(rng.ang_vel_z[1]),
        )

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel() == 0:
            return
        caps = self._axis_caps()
        n = env_ids.numel()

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
        # hold_atcap_episode: the lane is drawn only at episode start, so an
        # at-cap episode is at the cap for its whole length (see _resample).
        lane_open = self._episode_reset or not getattr(
            self.cfg, "hold_atcap_episode", False
        )
        if cap_frac > 0.0 and lane_open:
            sel = (
                torch.rand(n, device=self.device) <= cap_frac
            ) & ~self.is_standing_env[env_ids]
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
            sel &= ~self.is_atcap_env[env_ids]  # lanes are disjoint
            ids = env_ids[sel]
            if ids.numel() > 0:
                xy = self.vel_command_b[ids, :2]
                cur = torch.norm(xy, dim=1, keepdim=True).clamp(min=1e-3)
                lo, hi = self.cfg.lowspeed_range
                tgt = lo + torch.rand_like(cur) * (hi - lo)
                self.vel_command_b[ids, :2] = xy / cur * tgt
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_lowspeed_env[ids] = True

        self._yaw_lanes(env_ids, caps)

        # ---- probe lane ----
        self.is_probe_env[env_ids] = False
        frac = float(getattr(self.cfg, "rel_probe_envs", 0.0))
        if frac <= 0.0:
            return
        sel = torch.rand(n, device=self.device) <= frac
        sel &= ~self.is_standing_env[env_ids]
        sel &= ~self.is_lowspeed_env[env_ids]   # every lane is disjoint
        sel &= ~self.is_atcap_env[env_ids]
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

    def _yaw_lanes(self, env_ids: torch.Tensor, caps) -> None:
        """Opt-in V2-Yaw lanes: turn at speed, turn in place, straight at speed.

        Each lane takes a disjoint share of the envs not already standing, at
        cap or low-speed, and switches off heading/world/forward control for
        them so the sampled yaw command is what the policy sees. Turn signs are
        drawn 50/50. Then every non-heading env's yaw is clamped to the loose
        friction bound |w| <= mu*g/|vx| (``yaw_feasible_mu`` > 0).
        All fractions default to 0: nothing here runs for the existing tasks.
        """
        n = env_ids.numel()
        f_ts = float(getattr(self.cfg, "rel_turn_speed_envs", 0.0))
        f_tp = float(getattr(self.cfg, "rel_turn_place_envs", 0.0))
        f_st = float(getattr(self.cfg, "rel_straight_envs", 0.0))
        mu = float(getattr(self.cfg, "yaw_feasible_mu", 0.0))
        if f_ts + f_tp + f_st <= 0.0 and mu <= 0.0:
            return
        self.is_turn_speed_env[env_ids] = False
        self.is_turn_place_env[env_ids] = False
        self.is_straight_env[env_ids] = False
        if f_ts + f_tp + f_st > 0.0:
            free = ~(
                self.is_standing_env[env_ids]
                | self.is_atcap_env[env_ids]
                | self.is_lowspeed_env[env_ids]
            )
            u = torch.rand(n, device=self.device)
            lanes = (
                ("turn_speed", self.is_turn_speed_env, free & (u < f_ts)),
                ("turn_place", self.is_turn_place_env, free & (u >= f_ts) & (u < f_ts + f_tp)),
                ("straight", self.is_straight_env,
                 free & (u >= f_ts + f_tp) & (u < f_ts + f_tp + f_st)),
            )
            cap_x, cap_yaw = caps[0][env_ids], caps[2][env_ids]
            w_min = float(self.cfg.turn_min_yaw)
            lo, hi = (float(v) for v in self.cfg.lane_speed_frac)
            for kind, flag, sel in lanes:
                ids = env_ids[sel]
                if ids.numel() == 0:
                    continue
                flag[ids] = True
                self.is_heading_env[ids] = False
                self.is_world_env[ids] = False
                self.is_forward_env[ids] = False
                cx, cw = cap_x[sel], cap_yaw[sel]
                sign = torch.where(torch.rand_like(cx) < 0.5, -1.0, 1.0)
                w = sign * (w_min + torch.rand_like(cx) * (cw - w_min).clamp(min=0.0))
                vx = cx * (lo + torch.rand_like(cx) * (hi - lo))
                if kind == "turn_place":
                    vx = torch.zeros_like(cx)
                if kind == "straight":
                    w = torch.zeros_like(cx)
                self.vel_command_b[ids, 0] = vx
                self.vel_command_b[ids, 1] = 0.0
                self.vel_command_b[ids, 2] = w
                self.vel_command_w[ids] = self.vel_command_b[ids]
        if mu > 0.0:
            ids = env_ids[~self.is_heading_env[env_ids]]
            if ids.numel() > 0:
                bound = mu * 9.81 / self.vel_command_b[ids, 0].abs().clamp(min=1e-3)
                self.vel_command_b[ids, 2] = torch.maximum(
                    torch.minimum(self.vel_command_b[ids, 2], bound), -bound
                )
                self.vel_command_w[ids] = self.vel_command_b[ids]

    def _update_command(self) -> None:
        super()._update_command()
        if float(getattr(self.cfg, "yaw_ramp_frac", 0.0)) <= 0.0:
            return
        # Rate-limit the yaw command of ramp envs toward its sampled target
        # (joystick-like). Heading envs keep their controller's command and
        # standing envs stay at zero (both written by the base class above).
        step = float(self.cfg.yaw_ramp_rate) * float(self._env.step_dt)
        ramp = self.is_yaw_ramp_env & ~self.is_heading_env & ~self.is_standing_env
        delta = (self.yaw_target - self.yaw_applied).clamp(-step, step)
        new = torch.where(ramp, self.yaw_applied + delta, self.vel_command_b[:, 2])
        self.vel_command_b[:, 2] = new
        self.yaw_applied = new.clone()

    def _start_yaw_ramp(self, env_ids: torch.Tensor) -> None:
        frac = float(getattr(self.cfg, "yaw_ramp_frac", 0.0))
        if frac <= 0.0 or env_ids.numel() == 0:
            return
        if self._episode_reset:
            self.yaw_applied[env_ids] = 0.0  # every episode starts standing still
        self.yaw_target[env_ids] = self.vel_command_b[env_ids, 2]
        self.is_yaw_ramp_env[env_ids] = torch.rand(env_ids.numel(), device=self.device) < frac
        ramp = env_ids[self.is_yaw_ramp_env[env_ids]]
        self.vel_command_b[ramp, 2] = self.yaw_applied[ramp]
        stepped = env_ids[~self.is_yaw_ramp_env[env_ids]]
        self.yaw_applied[stepped] = self.vel_command_b[stepped, 2]

    def reset(self, env_ids: torch.Tensor | None) -> dict[str, float]:
        self._episode_reset = True
        try:
            extras = super().reset(env_ids)
        finally:
            self._episode_reset = False
        if getattr(self.cfg, "track_episodes", False):
            tag_episode_start(
                self._env,
                env_ids,
                self.is_atcap_env[env_ids],
                self.vel_command_b[env_ids, 0],
                float(self.cfg.ranges.lin_vel_x[1]),
            )
        return extras

    def _resample(self, env_ids: torch.Tensor) -> None:
        super()._resample(env_ids)
        if len(env_ids) == 0:
            return
        if not getattr(self.cfg, "track_episodes", False):
            self._start_yaw_ramp(env_ids)  # no-op unless yaw_ramp_frac > 0
            return
        # The cap this command was drawn under: the reward width reads it, so a
        # later cap change never alters the kernel of a running command.
        tag_command_cap(self._env, env_ids, float(self.cfg.ranges.lin_vel_x[1]))
        if self._episode_reset and getattr(self.cfg, "hold_atcap_episode", False):
            held = env_ids[self.is_atcap_env[env_ids]]
            if held.numel() > 0:
                # Straight, standing-start dash for the whole episode.
                self.vel_command_b[held, 1:] = 0.0
                self.vel_command_w[held] = self.vel_command_b[held]
                self.is_heading_env[held] = False
                self.is_world_env[held] = False
                self.time_left[held] = float(self._env.max_episode_length_s) + 1.0
        self._start_yaw_ramp(env_ids)

    def _accumulate_yaw_stats(self) -> None:
        """Per-episode yaw sums by behaviour (V2-Yaw), read by the yaw curriculum.

        * hold:  moving (|cmd_xy| > 0.3), |cmd_w| < 0.05: |w| and signed w.
        * left / right: |cmd_x| >= ``yaw_stat_speed``, cmd_w > 0.3 / < -0.3:
          |err| and |cmd| (relative error = sum|err| / sum|cmd|).
        * place: |cmd_xy| < 0.1, |cmd_w| > 0.3.
        Heading-controlled and standing envs are excluded.
        """
        w = self.robot.data.root_link_ang_vel_b[:, 2]
        c = self.vel_command_b
        cw, mag_xy = c[:, 2], torch.norm(c[:, :2], dim=1)
        ok = ~self.is_heading_env & ~self.is_standing_env
        err = (w - cw).abs()
        hold = (ok & (mag_xy > 0.3) & (cw.abs() < 0.05)).float()
        fast = ok & (c[:, 0].abs() >= float(self.cfg.yaw_stat_speed))
        place = ok & (mag_xy < 0.1) & (cw.abs() > 0.3)
        M = self.metrics
        M["yaw_hold_abs"] += w.abs() * hold
        M["yaw_hold_sgn"] += w * hold
        M["yaw_hold_cnt"] += hold
        for tag, sel in (("l", fast & (cw > 0.3)), ("r", fast & (cw < -0.3)), ("p", place)):
            sf = sel.float()
            M[f"yaw_{tag}_err"] += err * sf
            M[f"yaw_{tag}_mag"] += cw.abs() * sf
            M[f"yaw_{tag}_cnt"] += sf

    def _update_metrics(self) -> None:
        super()._update_metrics()
        if getattr(self.cfg, "track_episodes", False):
            accumulate_progress(
                self.metrics,
                self.robot.data.root_link_lin_vel_b[:, :2],
                self.vel_command_b[:, :2],
                self._env.step_dt,
            )
        if getattr(self.cfg, "track_atcap_err", False):
            # |cmd_x - v_x| over the held at-cap dash, after the standing-start
            # transient (atcap_settle_s); the speed curriculum averages it.
            settled = (
                self._env.episode_length_buf.float() * self._env.step_dt
                >= float(self.cfg.atcap_settle_s)
            )
            m = (self.is_atcap_env & settled).float()
            err = (self.vel_command_b[:, 0] - self.robot.data.root_link_lin_vel_b[:, 0]).abs()
            self.metrics[ATCAP_ERR_KEY] += err * m
            self.metrics[ATCAP_STEPS_KEY] += m
            if getattr(self.cfg, "track_atcap_yaw", False):
                self.metrics[ATCAP_YAW_KEY] += self.robot.data.root_link_ang_vel_b[:, 2].abs() * m
        if getattr(self.cfg, "track_yaw_stats", False):
            self._accumulate_yaw_stats()
        yaw = self.robot.data.heading_w
        c, s = torch.cos(yaw), torch.sin(yaw)
        vx, vy = self.vel_command_b[:, 0], self.vel_command_b[:, 1]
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
        certifies = ~self.is_probe_env
        for name, cmd_a, v_a, cap_a, ok in (
            ("x", self.vel_command_b[:, 0], v_xy[:, 0], cap_x, certifies),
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
            hi = (mag_a > thr_a) & ok
            # LOW band: slow but genuinely moving. The floor keeps out near-zero
            # commands; the ceiling keeps it disjoint from the high band at any cap.
            lo = (
                (mag_a > self.cfg.low_band_floor)
                & (mag_a < self.cfg.low_band_ceil)
                & ok
            )
            for tag, sel in (("band", hi), ("lo", lo)):
                self.metrics[f"{tag}_{name}_err"] += torch.where(sel, err_a, zero)
                self.metrics[f"{tag}_{name}_mag"] += torch.where(sel, mag_a, zero)
                self.metrics[f"{tag}_{name}_cnt"] += sel.float()


YAW_STAT_KEYS = (
    "yaw_hold_abs", "yaw_hold_sgn", "yaw_hold_cnt",
    "yaw_l_err", "yaw_l_mag", "yaw_l_cnt",
    "yaw_r_err", "yaw_r_mag", "yaw_r_cnt",
    "yaw_p_err", "yaw_p_mag", "yaw_p_cnt",
)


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

    track_episodes: bool = False
    """Tracking speed curriculum hooks (``xterra_loco/curriculum``): progress
    metrics, per-episode version tags and the per-command cap the reward width
    reads. False leaves the term exactly as before."""
    track_atcap_err: bool = False
    """Accumulate the per-episode at-cap speed error |cmd_x - v_x| (after
    ``atcap_settle_s``) for the speed curriculum's absolute-error check.
    False leaves the term exactly as before."""
    atcap_settle_s: float = 1.0
    """Seconds after episode start excluded from the at-cap error (the
    standing-start acceleration)."""
    hold_atcap_episode: bool = False
    """Draw the at-cap lane only at episode start and hold it (x at the cap,
    y = yaw = 0, no heading or world-frame control) for the whole episode.
    Requires ``track_episodes``."""

    # ---- V2-Yaw (all opt-in; the defaults leave the term exactly as before) ----
    track_atcap_yaw: bool = False
    """Accumulate |yaw rate| over the settled at-cap steps (heading-hold gate of
    the speed curriculum). Requires ``track_atcap_err``."""
    track_yaw_stats: bool = False
    """Per-episode yaw sums by behaviour (hold / left / right / in place) for the
    yaw curriculum and logs."""
    yaw_stat_speed: float = 1.0
    """|cmd_x| [m/s] from which a turn counts as 'at speed' in the yaw stats."""
    rel_turn_speed_envs: float = 0.0
    """Fraction of free envs in the turn-at-speed lane: vx in ``lane_speed_frac``
    x cap, vy 0, yaw +-[turn_min_yaw, yaw cap] (sign 50/50)."""
    rel_turn_place_envs: float = 0.0
    """Fraction of free envs in the turn-in-place lane: vx = vy = 0, yaw as above."""
    rel_straight_envs: float = 0.0
    """Fraction of free envs in the straight lane: vx in ``lane_speed_frac`` x cap,
    vy = yaw = 0, no heading control."""
    lane_speed_frac: tuple[float, float] = (0.5, 1.0)
    """Forward speed of the turn-at-speed and straight lanes, as a fraction of the cap."""
    turn_min_yaw: float = 0.3
    """Smallest |yaw| [rad/s] drawn in the turn lanes."""
    yaw_feasible_mu: float = 0.0
    """>0: clamp every non-heading env's yaw to mu*g/|vx| (loose friction bound
    on lateral acceleration v*w). Not applied to heading envs."""
    yaw_ramp_frac: float = 0.0
    """Fraction of resamples whose yaw command ramps to the new value at
    ``yaw_ramp_rate`` instead of stepping (0 disables)."""
    yaw_ramp_rate: float = 2.0
    """Yaw ramp rate [rad/s^2]."""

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
