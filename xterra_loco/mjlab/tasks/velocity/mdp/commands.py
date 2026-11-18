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
        self._resample_lanes(env_ids)
        self._apply_terrain_speed_caps(env_ids)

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
        self.vel_command_b[env_ids, :2] = xy * scale.unsqueeze(1)
        # World-frame envs rebuild the body command from vel_command_w every
        # step; a rotation keeps the norm, so the same factor applies.
        self.vel_command_w[env_ids, :2] *= scale.unsqueeze(1)

    def _update_command(self) -> None:
        super()._update_command()
        # Heading envs rewrite the yaw command every step (clipped to the cfg
        # range only), so the per-column yaw cap must be re-applied here.
        table = self._terrain_cap_table()
        if table is None:
            return
        ycap = table[self._env.scene.terrain.terrain_types.long(), 1]
        if torch.isfinite(ycap).any():
            self.vel_command_b[:, 2] = torch.clamp(self.vel_command_b[:, 2], -ycap, ycap)

    def _resample_lanes(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        self.time_since_resample[env_ids] = 0.0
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
        if cap_frac > 0.0:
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
            sel &= ~self.is_atcap_env[env_ids] & ~self.is_lowspeed_env[env_ids]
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
        self.time_since_resample += dt
        settle = float(getattr(self.cfg, "band_settle_s", 0.0))
        certifies = ~self.is_probe_env & (self.time_since_resample >= settle)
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
    band_settle_s: float = 0.0
    """Seconds after each twist resample that the band/lo accumulators ignore,
    so the speed gate scores steady-state tracking rather than the transient
    of chasing a new command. 0.0 (phase1) scores every step."""

    rel_axis_only_envs: float = 0.0
    """Fraction of non-standing, non-heading envs given a PURE lateral or PURE
    yaw command each resample (50/50), magnitude uniform on
    ``[axis_only_min_frac * cap, cap]`` with random sign. 0.0 disables."""
    axis_only_min_frac: float = 0.4
    terrain_speed_caps: dict[str, float] = field(default_factory=dict)
    """``{sub_terrain name: max ||cmd_xy||}``, applied after every lane in
    curriculum mode. Empty (default) caps nothing."""
    terrain_yaw_caps: dict[str, float] = field(default_factory=dict)
    """``{sub_terrain name: max |wz|}`` [rad/s], same mechanism."""

    def build(self, env: ManagerBasedRlEnv) -> XTerraVelocityCommand:
        return XTerraVelocityCommand(self, env)


class XTerraRunVelocityCommand(XTerraVelocityCommand):
    """:class:`XTerraVelocityCommand` + three command-side pieces for running.

    Sampling order per resample: the parent's lanes, then the DASH lane, then the
    terrain caps, then (episode starts only) the CONTINUE clamp or the START ramp.

    * **Dash episodes** (``rel_dash_envs``): at each episode start, a share of
      the envs on the ``dash_terrains`` columns become DASH episodes for the
      whole episode: every segment is a straight forward command
      ``vx ~ U(dash_range)``, ``vy = wz = 0``, whatever the speed cap is. Only
      once the cap has reached ``dash_min_cap`` (a robot that cannot yet run at
      2.5 m/s learns nothing from a 6 m/s command but falling). The tracking
      curriculum only raises the cap once the fleet tracks AT it, and a rolling
      policy never gets there, so without this the robot is never asked for a
      running speed. Dash envs are flagged as probe envs, so they never enter the
      band accumulators; being whole episodes, their falls never reach the speed
      exam either (it judges an episode only if it spent steps in the band).
    * **Continue clamp** (``continue_max_jump``): an episode that the
      ``continue_from_recorded_state`` reset event restarted at speed gets a
      first command within ``+-continue_max_jump`` of its forward speed (read
      from ``env._xt_continue_vx``, written by that event). A standing command
      is turned into a forward one (a stop from 5 m/s is the same jump).
    * **Start ramp** (``start_ramp_s``): every other episode start ramps the
      ``xy`` command linearly from 0 to the sampled value over ``start_ramp_s``
      seconds (yaw and heading untouched), so a robot at rest is not paid to
      jump to 6 m/s in one step. Keep ``band_settle_s >= start_ramp_s`` so the
      ramp never enters the speed exam.
    """

    cfg: "XTerraRunVelocityCommandCfg"

    def __init__(self, cfg: "XTerraRunVelocityCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.is_dash_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_dash_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.ramp_target_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self.ramp_time_left = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # command_counter is 0 only on the resample made by reset() (it is
        # incremented after _resample_command returns).
        start = self.command_counter[env_ids] == 0
        self._resample_lanes(env_ids)
        self._apply_dash_lane(env_ids, start)
        self._apply_terrain_speed_caps(env_ids)
        cont = self._apply_continue_clamp(env_ids, start)
        self._start_ramp(env_ids, start & ~cont)

    def _dash_column_mask(self, env_ids: torch.Tensor) -> torch.Tensor:
        """True for envs on a ``dash_terrains`` column (all envs when the tuple is
        empty or the terrain is not in curriculum mode, e.g. play)."""
        names = tuple(self.cfg.dash_terrains)
        every = torch.ones(env_ids.numel(), dtype=torch.bool, device=self.device)
        terrain = getattr(self._env.scene, "terrain", None)
        gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
        if not names or terrain is None or gen is None or not gen.curriculum:
            return every
        sub = list(gen.sub_terrains.keys())
        unknown = sorted(set(names) - set(sub))
        if unknown:
            raise ValueError(f"dash_terrains {unknown} not in sub_terrains {sub}")
        types = terrain.terrain_types[env_ids]
        mask = torch.zeros_like(every)
        for n in names:
            mask |= types == sub.index(n)
        return mask

    def _apply_dash_lane(self, env_ids: torch.Tensor, start: torch.Tensor) -> None:
        self.is_dash_env[env_ids] = False
        frac = float(self.cfg.rel_dash_envs)
        if frac <= 0.0 or env_ids.numel() == 0:
            return
        # Dash is drawn once per EPISODE; mid-episode resamples keep it.
        start_ids = env_ids[start]
        if start_ids.numel() > 0:
            pick = torch.rand(start_ids.numel(), device=self.device) <= frac
            pick &= self._dash_column_mask(start_ids)
            if float(self.cfg.ranges.lin_vel_x[1]) < float(self.cfg.dash_min_cap):
                pick = torch.zeros_like(pick)
            self.is_dash_episode[start_ids] = pick
        ids = env_ids[self.is_dash_episode[env_ids]]
        if ids.numel() == 0:
            return
        lo, hi = self.cfg.dash_range
        cmd = torch.zeros(ids.numel(), 3, device=self.device)
        cmd[:, 0] = lo + torch.rand(ids.numel(), device=self.device) * (hi - lo)
        self.vel_command_b[ids] = cmd
        self.vel_command_w[ids] = cmd
        # Straight dash: never standing, no heading chase, no world-frame rotation.
        self.is_standing_env[ids] = False
        self.is_heading_env[ids] = False
        self.is_world_env[ids] = False
        # A dash replaces whatever lane the env drew; it never certifies.
        self.is_atcap_env[ids] = False
        self.is_lowspeed_env[ids] = False
        self.is_axis_only_env[ids] = False
        self.is_probe_env[ids] = True
        self.probe_axis[ids] = 0
        self.is_dash_env[ids] = True

    def _apply_continue_clamp(self, env_ids: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        """Clamp the first command of continued episodes; returns their mask."""
        flags = getattr(self._env, "_xt_continued", None)
        jump = float(self.cfg.continue_max_jump)
        if flags is None or jump <= 0.0:
            return torch.zeros_like(start)
        cont = start & flags[env_ids]
        ids = env_ids[cont]
        if ids.numel() == 0:
            return cont
        v = self._env._xt_continue_vx[ids]
        self.is_standing_env[ids] = False
        self.vel_command_b[ids, 0] = torch.clamp(self.vel_command_b[ids, 0], v - jump, v + jump)
        self.vel_command_w[ids] = self.vel_command_b[ids]
        return cont

    def _start_ramp(self, env_ids: torch.Tensor, ramp: torch.Tensor) -> None:
        # Any resample cancels a ramp in progress; only fresh at-rest starts get one.
        self.ramp_time_left[env_ids] = 0.0
        ramp_s = float(self.cfg.start_ramp_s)
        if ramp_s <= 0.0:
            return
        # Standing envs are zeroed every step by the parent, world envs rebuild
        # their body command every step: neither holds a ramp.
        ramp &= ~self.is_standing_env[env_ids] & ~self.is_world_env[env_ids]
        ids = env_ids[ramp]
        if ids.numel() == 0:
            return
        self.ramp_target_xy[ids] = self.vel_command_b[ids, :2]
        self.ramp_time_left[ids] = ramp_s
        self.vel_command_b[ids, :2] = 0.0

    def compute(self, dt: float) -> None:
        # The ramp advances by the dt the manager passes: ``env.reset()`` calls
        # ``compute(dt=0.0)``, so a fresh episode's first observation sees 0.
        super().compute(dt)
        ramp_s = float(self.cfg.start_ramp_s)
        if ramp_s <= 0.0:
            return
        active = self.ramp_time_left > 0.0   # no host sync: masked update below
        self.ramp_time_left = torch.clamp(self.ramp_time_left - dt, min=0.0)
        frac = 1.0 - self.ramp_time_left / ramp_s
        self.vel_command_b[:, :2] = torch.where(
            active.unsqueeze(1),
            self.ramp_target_xy * frac.unsqueeze(1),
            self.vel_command_b[:, :2],
        )


@dataclass(kw_only=True)
class XTerraRunVelocityCommandCfg(XTerraVelocityCommandCfg):
    """``XTerraVelocityCommandCfg`` bound to :class:`XTerraRunVelocityCommand`.
    Every new field defaults to off."""

    rel_dash_envs: float = 0.0
    """Fraction of episodes on ``dash_terrains`` that are DASH episodes (every
    segment a straight dash, replacing the lane drawn). 0.0 disables."""
    dash_min_cap: float = 0.0
    """Dash episodes start only once the forward speed cap
    (``ranges.lin_vel_x[1]``, owned by the speed curriculum) is at least this."""
    dash_range: tuple[float, float] = (4.5, 7.0)
    """Dash forward command range [m/s], independent of the speed cap."""
    dash_terrains: tuple[str, ...] = ("flat",)
    """Sub-terrain columns that get dashes; empty = every column. The terrain
    speed caps are applied after the dash, so a capped column caps it anyway."""
    continue_max_jump: float = 0.0
    """Max |first command - forward speed| [m/s] of an episode restarted at speed
    by ``continue_from_recorded_state``. 0.0 disables the clamp."""
    start_ramp_s: float = 0.0
    """Seconds over which an at-rest episode start ramps its xy command up from
    0. 0.0 disables the ramp."""

    def build(self, env: ManagerBasedRlEnv) -> XTerraRunVelocityCommand:
        return XTerraRunVelocityCommand(self, env)


class XTerraStrideVelocityCommand(XTerraRunVelocityCommand):
    """:class:`XTerraRunVelocityCommand` + steering at running speed.

    * **Yaw safety envelope.** Lateral acceleration is ``v * wz``; the trunk
      tips over at roughly ``g * 0.198 / 0.43 ~ 4.5 m/s^2`` (half track over
      running COM height, less with a raised payload or two wheels down), so
      ``wz = 1 rad/s`` at 6 m/s cannot be tracked safely. ``yaw_target`` is the
      commanded yaw rate clipped to ``+-lat_acc_max / max(|vx_cmd|, 0.1)``,
      recomputed every step for every env (heading envs included). Rewards
      that read ``yaw_target`` (``rewards.track_ang_vel_z_*_safe``) pay for
      turning as much as is safe; the policy observes the raw command, so an
      over-envelope command (as an RC stick at full deflection sends) teaches
      "turn up to the envelope and stay up", not "fall".
    * **Turning dashes.** Every segment of a non-heading dash draws its yaw:
      ``dash_straight_frac`` straight, ``dash_over_frac`` beyond the envelope
      (up to ``dash_wz_max``), the rest uniform inside it.
    * **Heading dashes.** ``dash_heading_frac`` of the dash EPISODES hold a
      heading instead (target = current heading + U(+-dash_heading_range)),
      like the evaluator's driver holding the start line.
    * **Rough-ground dashes.** ``dash_terrain_ranges`` overrides the dash
      forward range per sub-terrain column (e.g. slower on ``random_rough``);
      list the column in ``dash_terrains`` too.
    * **Launch window.** An at-rest dash start opens a ``launch_window_s``
      window (``launch_time_left``) read by ``rewards.launch_accel``.
    """

    def __init__(self, cfg: "XTerraStrideVelocityCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        z = lambda: torch.zeros(self.num_envs, device=self.device)  # noqa: E731
        self.yaw_target = z()
        self.launch_time_left = z()
        self.is_heading_dash = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def yaw_envelope(self, vx: torch.Tensor) -> torch.Tensor:
        """Largest safe |wz| [rad/s] at forward speed ``vx``."""
        return float(self.cfg.lat_acc_max) / vx.abs().clamp(min=0.1)

    def _apply_dash_lane(self, env_ids: torch.Tensor, start: torch.Tensor) -> None:
        super()._apply_dash_lane(env_ids, start)
        cfg = self.cfg
        start_ids = env_ids[start]
        if start_ids.numel() > 0:
            pick = torch.rand(start_ids.numel(), device=self.device) < float(cfg.dash_heading_frac)
            self.is_heading_dash[start_ids] = pick & self.is_dash_episode[start_ids]
        ids = env_ids[self.is_dash_env[env_ids]]
        n = ids.numel()
        if n == 0:
            return
        # Per-column forward range (e.g. slower dashes on rough ground).
        ranges = dict(cfg.dash_terrain_ranges or {})
        if ranges:
            terrain = getattr(self._env.scene, "terrain", None)
            gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
            if terrain is not None and gen is not None and gen.curriculum:
                sub = list(gen.sub_terrains.keys())
                types = terrain.terrain_types[ids]
                for name, (lo, hi) in ranges.items():
                    m = types == sub.index(name)
                    if bool(m.any()):
                        k = int(m.sum())
                        self.vel_command_b[ids[m], 0] = lo + torch.rand(k, device=self.device) * (hi - lo)
        # Yaw for non-heading dashes: straight / inside the envelope / beyond it.
        vx = self.vel_command_b[ids, 0]
        env_lim = torch.clamp(self.yaw_envelope(vx), max=float(cfg.dash_wz_max))
        u = torch.rand(n, device=self.device)
        sign = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        wz_in = sign * torch.rand(n, device=self.device) * env_lim
        wz_over = sign * (env_lim + torch.rand(n, device=self.device)
                          * (float(cfg.dash_wz_max) - env_lim).clamp(min=0.0))
        straight = u < float(cfg.dash_straight_frac)
        over = u >= 1.0 - float(cfg.dash_over_frac)
        wz = torch.where(straight, torch.zeros_like(vx), torch.where(over, wz_over, wz_in))
        self.vel_command_b[ids, 2] = wz
        # Heading dashes: the heading controller sets wz every step.
        hd = self.is_heading_dash[ids]
        if bool(hd.any()):
            h_ids = ids[hd]
            rng = float(cfg.dash_heading_range)
            self.is_heading_env[h_ids] = True
            self.heading_target[h_ids] = self.robot.data.heading_w[h_ids] + (
                torch.rand(h_ids.numel(), device=self.device) * 2.0 - 1.0) * rng
        self.vel_command_w[ids] = self.vel_command_b[ids]

    def _start_ramp(self, env_ids: torch.Tensor, ramp: torch.Tensor) -> None:
        super()._start_ramp(env_ids, ramp)
        self.launch_time_left[env_ids] = 0.0
        ids = env_ids[ramp & self.is_dash_env[env_ids]]
        if ids.numel() > 0:
            self.launch_time_left[ids] = float(self.cfg.launch_window_s)

    def compute(self, dt: float) -> None:
        super().compute(dt)
        self.launch_time_left = torch.clamp(self.launch_time_left - dt, min=0.0)
        lim = self.yaw_envelope(self.vel_command_b[:, 0])
        self.yaw_target = torch.maximum(torch.minimum(self.vel_command_b[:, 2], lim), -lim)


@dataclass(kw_only=True)
class XTerraStrideVelocityCommandCfg(XTerraRunVelocityCommandCfg):
    """``XTerraRunVelocityCommandCfg`` bound to :class:`XTerraStrideVelocityCommand`."""

    lat_acc_max: float = 2.5
    """Yaw safety envelope: largest lateral acceleration ``|vx * wz|`` [m/s^2]
    the yaw rewards pay for."""
    dash_wz_max: float = 1.0
    """Largest dash yaw command [rad/s] (beyond-envelope segments go up to it)."""
    dash_straight_frac: float = 0.3
    dash_over_frac: float = 0.2
    dash_heading_frac: float = 0.25
    """Share of dash EPISODES that hold a heading instead of a yaw rate."""
    dash_heading_range: float = 0.5236
    """Heading-dash target offset from the current heading, +- [rad] (30 deg)."""
    dash_terrain_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    """``{sub_terrain: (lo, hi)}`` dash forward range override per column."""
    launch_window_s: float = 0.0
    """Seconds after an at-rest dash start during which ``launch_time_left > 0``."""

    def build(self, env: ManagerBasedRlEnv) -> XTerraStrideVelocityCommand:
        return XTerraStrideVelocityCommand(self, env)


class XTerraSprintVelocityCommand(XTerraStrideVelocityCommand):
    """:class:`XTerraStrideVelocityCommand` plus a **step-start lane**.

    ``rel_step_envs`` of the episode starts on the ``dash_terrains`` columns that
    did not draw a dash become STEP episodes: the robot starts at rest and gets
    ``vx ~ U(step_range)`` at once, with NO start ramp (``step_yaw_frac`` of them
    also a yaw rate inside the lateral-acceleration envelope). This is exactly
    the proxy's ``sweep_vx_*`` / ``yaw_speed_*`` start, where the
    ``highspeed_stride3_gait_eval`` run stood still for 2.0-3.5 m/s commands
    (CHANGES §9). Step episodes are not scored by the speed exam (no at-cap /
    probe flags); later resamples in the episode are ordinary.
    """

    def __init__(self, cfg: "XTerraSprintVelocityCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.is_step_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _apply_dash_lane(self, env_ids: torch.Tensor, start: torch.Tensor) -> None:
        super()._apply_dash_lane(env_ids, start)
        cfg = self.cfg
        frac = float(cfg.rel_step_envs)
        start_ids = env_ids[start]
        self.is_step_episode[start_ids] = False
        if frac <= 0.0 or start_ids.numel() == 0:
            return
        pick = torch.rand(start_ids.numel(), device=self.device) < frac
        pick &= self._dash_column_mask(start_ids) & ~self.is_dash_episode[start_ids]
        flags = getattr(self._env, "_xt_continued", None)
        if flags is not None:  # continued episodes start at speed, not at rest
            pick &= ~flags[start_ids]
        ids = start_ids[pick]
        if ids.numel() == 0:
            return
        lo, hi = cfg.step_range
        n = ids.numel()
        cmd = torch.zeros(n, 3, device=self.device)
        cmd[:, 0] = lo + torch.rand(n, device=self.device) * (hi - lo)
        if cfg.step_range_hi is not None and float(cfg.step_hi_frac) > 0.0:
            hlo, hhi = cfg.step_range_hi
            hi_pick = torch.rand(n, device=self.device) < float(cfg.step_hi_frac)
            cmd[:, 0] = torch.where(
                hi_pick, hlo + torch.rand(n, device=self.device) * (hhi - hlo), cmd[:, 0])
        turn = torch.rand(n, device=self.device) < float(cfg.step_yaw_frac)
        lim = torch.clamp(self.yaw_envelope(cmd[:, 0]), max=float(cfg.step_wz_max))
        cmd[:, 2] = torch.where(turn, (2.0 * torch.rand(n, device=self.device) - 1.0) * lim, 0.0)
        self.vel_command_b[ids] = cmd
        self.vel_command_w[ids] = cmd
        self.is_standing_env[ids] = False
        self.is_heading_env[ids] = False
        self.is_world_env[ids] = False
        self.is_atcap_env[ids] = False
        self.is_lowspeed_env[ids] = False
        self.is_axis_only_env[ids] = False
        self.is_probe_env[ids] = False
        self.is_step_episode[ids] = True

    def _start_ramp(self, env_ids: torch.Tensor, ramp: torch.Tensor) -> None:
        super()._start_ramp(env_ids, ramp & ~self.is_step_episode[env_ids])


@dataclass(kw_only=True)
class XTerraSprintVelocityCommandCfg(XTerraStrideVelocityCommandCfg):
    """``XTerraStrideVelocityCommandCfg`` + the step-start lane."""

    rel_step_envs: float = 0.0
    """Share of episode starts (on ``dash_terrains``, non-dash) that are STEP episodes."""
    step_range: tuple[float, float] = (1.5, 4.5)
    """Forward step command [m/s], applied from rest with no ramp."""
    step_range_hi: tuple[float, float] | None = None
    """Optional second forward range (full launches); None = off."""
    step_hi_frac: float = 0.0
    """Share of step episodes drawn from ``step_range_hi`` instead of ``step_range``."""
    step_yaw_frac: float = 0.3
    """Share of step episodes that also turn (inside the yaw envelope)."""
    step_wz_max: float = 0.8

    def build(self, env: ManagerBasedRlEnv) -> XTerraSprintVelocityCommand:
        return XTerraSprintVelocityCommand(self, env)


class XTerraSprint3VelocityCommand(XTerraSprintVelocityCommand):
    """:class:`XTerraSprintVelocityCommand` plus an **eval-dash lane** and its metric.

    ``rel_evaldash_envs`` of the at-rest episode starts on the
    ``evaldash_terrains`` columns (not continued from a recorded state) become
    EVAL DASHES: one straight command ``(U(evaldash_range), 0, 0)`` held for the
    whole episode, every 4.5 s resample included. That is the evaluator's 100 m
    dash (standing start, one straight command). They start like any dash (the
    0.5 s start ramp and the launch window) and never certify (probe flags).

    Metric: ``evaldash_v_sum`` / ``evaldash_cnt`` accumulate the body-frame
    forward speed over the first ``evaldash_window_s`` of those episodes (18 s
    covers a 100 m dash at 5.5+ m/s). Both are logged per episode as
    ``Metrics/twist/evaldash_*`` means over the reset envs, so

        mean dash speed = Metrics/twist/evaldash_v_sum / Metrics/twist/evaldash_cnt

    the training-time signal to pick checkpoints by (after Soumil's Run 4 dash
    lane, ``tg-teacher-wip`` ``3c7e442``).
    """

    def __init__(self, cfg: "XTerraSprint3VelocityCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.is_evaldash_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.evaldash_vx = torch.zeros(self.num_envs, device=self.device)
        self.metrics["evaldash_v_sum"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["evaldash_cnt"] = torch.zeros(self.num_envs, device=self.device)

    def _column_mask(self, env_ids: torch.Tensor, names: tuple[str, ...]) -> torch.Tensor:
        """True for envs on one of the ``names`` columns (all envs when ``names`` is
        empty or the terrain is not in curriculum mode, e.g. play)."""
        every = torch.ones(env_ids.numel(), dtype=torch.bool, device=self.device)
        terrain = getattr(self._env.scene, "terrain", None)
        gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
        if not names or terrain is None or gen is None or not gen.curriculum:
            return every
        sub = list(gen.sub_terrains.keys())
        unknown = sorted(set(names) - set(sub))
        if unknown:
            raise ValueError(f"evaldash_terrains {unknown} not in sub_terrains {sub}")
        types = terrain.terrain_types[env_ids]
        mask = torch.zeros_like(every)
        for n in names:
            mask |= types == sub.index(n)
        return mask

    def _apply_dash_lane(self, env_ids: torch.Tensor, start: torch.Tensor) -> None:
        super()._apply_dash_lane(env_ids, start)
        cfg = self.cfg
        start_ids = env_ids[start]
        if start_ids.numel() > 0:
            self.is_evaldash_episode[start_ids] = False
            frac = float(cfg.rel_evaldash_envs)
            if frac > 0.0:
                pick = torch.rand(start_ids.numel(), device=self.device) < frac
                pick &= self._column_mask(start_ids, tuple(cfg.evaldash_terrains))
                flags = getattr(self._env, "_xt_continued", None)
                if flags is not None:  # continued episodes start at speed, not at rest
                    pick &= ~flags[start_ids]
                ids = start_ids[pick]
                if ids.numel() > 0:
                    lo, hi = cfg.evaldash_range
                    self.evaldash_vx[ids] = lo + torch.rand(ids.numel(), device=self.device) * (hi - lo)
                    self.is_evaldash_episode[ids] = True
                    # A dash episode (start ramp + launch window), never a step start
                    # or a heading dash.
                    self.is_dash_episode[ids] = True
                    self.is_step_episode[ids] = False
                    self.is_heading_dash[ids] = False
        ids = env_ids[self.is_evaldash_episode[env_ids]]
        if ids.numel() == 0:
            return
        cmd = torch.zeros(ids.numel(), 3, device=self.device)
        cmd[:, 0] = self.evaldash_vx[ids]
        self.vel_command_b[ids] = cmd
        self.vel_command_w[ids] = cmd
        self.is_standing_env[ids] = False
        self.is_heading_env[ids] = False
        self.is_world_env[ids] = False
        self.is_atcap_env[ids] = False
        self.is_lowspeed_env[ids] = False
        self.is_axis_only_env[ids] = False
        self.is_probe_env[ids] = True
        self.probe_axis[ids] = 0
        self.is_dash_env[ids] = True

    def _update_metrics(self) -> None:
        super()._update_metrics()
        t = self._env.episode_length_buf.float() * self._env.step_dt
        sel = self.is_evaldash_episode & (t <= float(self.cfg.evaldash_window_s))
        vx = self.robot.data.root_link_lin_vel_b[:, 0]
        self.metrics["evaldash_v_sum"] += torch.where(sel, vx, torch.zeros_like(vx))
        self.metrics["evaldash_cnt"] += sel.float()


@dataclass(kw_only=True)
class XTerraSprint3VelocityCommandCfg(XTerraSprintVelocityCommandCfg):
    """``XTerraSprintVelocityCommandCfg`` + the eval-dash lane."""

    rel_evaldash_envs: float = 0.0
    """Share of at-rest episode starts on ``evaldash_terrains`` that are EVAL DASHES."""
    evaldash_range: tuple[float, float] = (5.5, 6.5)
    """Forward command [m/s] held for the whole eval-dash episode."""
    evaldash_terrains: tuple[str, ...] = ("flat",)
    """Sub-terrain columns that get eval dashes; empty = every column."""
    evaldash_window_s: float = 18.0
    """Seconds from the episode start over which the dash metric averages."""

    def build(self, env: ManagerBasedRlEnv) -> XTerraSprint3VelocityCommand:
        return XTerraSprint3VelocityCommand(self, env)


class XTerraSprint5VelocityCommand(XTerraSprint3VelocityCommand):
    """:class:`XTerraSprint3VelocityCommand` plus a **stop lane**.

    ``rel_stop_dash`` of the (non eval-) dash episodes release the stick at
    ``U(stop_after_range)`` seconds into the episode: from then on the command
    is held at zero (any resample or ramp overridden every step) and the env is
    flagged standing, so the robot has to brake from running speed and settle
    back into the calibrated stance. That is the real run's end (and eval v3's
    ``dash100_stop``); in gait_sprint4 no episode ever stopped from speed, and
    the stance at rest was 0.19 rad off ``default_joint_pos``.
    """

    def __init__(self, cfg: "XTerraSprint5VelocityCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.stop_time = torch.full((self.num_envs,), float("inf"), device=self.device)

    def _apply_dash_lane(self, env_ids: torch.Tensor, start: torch.Tensor) -> None:
        super()._apply_dash_lane(env_ids, start)
        cfg = self.cfg
        start_ids = env_ids[start]
        if start_ids.numel() == 0:
            return
        self.stop_time[start_ids] = float("inf")
        frac = float(cfg.rel_stop_dash)
        if frac <= 0.0:
            return
        pick = torch.rand(start_ids.numel(), device=self.device) < frac
        pick &= self.is_dash_episode[start_ids] & ~self.is_evaldash_episode[start_ids]
        ids = start_ids[pick]
        if ids.numel() > 0:
            lo, hi = cfg.stop_after_range
            self.stop_time[ids] = lo + torch.rand(ids.numel(), device=self.device) * (hi - lo)

    def compute(self, dt: float) -> None:
        super().compute(dt)
        t = self._env.episode_length_buf.float() * self._env.step_dt
        stop = t >= self.stop_time
        if bool(stop.any()):
            ids = stop.nonzero(as_tuple=False).squeeze(-1)
            self.vel_command_b[ids] = 0.0
            self.vel_command_w[ids] = 0.0
            self.ramp_time_left[ids] = 0.0
            self.yaw_target[ids] = 0.0
            self.is_standing_env[ids] = True
            self.is_heading_env[ids] = False
            self.is_heading_dash[ids] = False


@dataclass(kw_only=True)
class XTerraSprint5VelocityCommandCfg(XTerraSprint3VelocityCommandCfg):
    """``XTerraSprint3VelocityCommandCfg`` + the stop lane."""

    rel_stop_dash: float = 0.0
    """Share of (non eval-) dash episodes that release the stick mid-episode. 0 disables."""
    stop_after_range: tuple[float, float] = (3.0, 8.0)
    """Seconds into the episode at which the stick is released [s]."""

    def build(self, env: ManagerBasedRlEnv) -> XTerraSprint5VelocityCommand:
        return XTerraSprint5VelocityCommand(self, env)


class XTerraSprint6VelocityCommand(XTerraSprint5VelocityCommand):
    """:class:`XTerraSprint5VelocityCommand` plus a **cruise lane**.

    ``rel_cruise_dash`` of the dash episodes that are neither eval dashes nor
    stop-lane dashes become CRUISE episodes: a straight forward command
    (``wz = 0``, no heading) inside ``cruise_range``, the eval-v3 velocity
    ladder's case (one constant speed held for seconds). The first command is
    drawn per 0.5 m/s bin with weights that favour the bins the policy rides
    worst (``cruise_floor`` of the mass uniform); every later resample moves
    to ``clip(v_body + U(+-cruise_step), cruise_range)``: adaptive command
    scheduling ("Extending the speed limit", literature review #20, Delta v =
    1 m/s), so speed changes are practised one rung at a time.

    Badness per bin: an EMA (rate ``cruise_ema``) of ``|g_y| + |v_x - cmd| /
    cmd`` (roll lean plus relative tracking error) over the cruise envs that
    are not ramping, logged as ``Metrics/twist/cruise_badness_worst``.
    """

    def __init__(self, cfg: "XTerraSprint6VelocityCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        lo, hi = cfg.cruise_range
        self.n_cruise_bins = max(int(round((hi - lo) / float(cfg.cruise_bin))), 1)
        self.cruise_badness = torch.ones(self.n_cruise_bins, device=self.device)
        self.is_cruise_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.metrics["cruise_badness_worst"] = torch.zeros(self.num_envs, device=self.device)

    def cruise_bin_weights(self) -> torch.Tensor:
        """``[n_bins]`` sampling probabilities of the first cruise command."""
        floor = float(self.cfg.cruise_floor)
        bad = self.cruise_badness.clamp(min=0.0)
        tot = bad.sum()
        share = bad / tot if float(tot) > 0.0 else torch.full_like(bad, 1.0 / bad.numel())
        return floor / bad.numel() + (1.0 - floor) * share

    def _apply_dash_lane(self, env_ids: torch.Tensor, start: torch.Tensor) -> None:
        super()._apply_dash_lane(env_ids, start)
        cfg = self.cfg
        lo, hi = cfg.cruise_range
        start_ids = env_ids[start]
        if start_ids.numel() > 0:
            self.is_cruise_episode[start_ids] = False
            frac = float(cfg.rel_cruise_dash)
            if frac > 0.0:
                pick = torch.rand(start_ids.numel(), device=self.device) < frac
                pick &= self.is_dash_episode[start_ids] & ~self.is_evaldash_episode[start_ids]
                pick &= torch.isinf(self.stop_time[start_ids])
                self.is_cruise_episode[start_ids] = pick
        ids = env_ids[self.is_cruise_episode[env_ids]]
        n = ids.numel()
        if n == 0:
            return
        first = (self.command_counter[ids] == 0)
        vx = torch.empty(n, device=self.device)
        if bool(first.any()):
            k = int(first.sum())
            b = torch.multinomial(self.cruise_bin_weights(), k, replacement=True).float()
            width = (hi - lo) / self.n_cruise_bins
            vx[first] = lo + (b + torch.rand(k, device=self.device)) * width
        if bool((~first).any()):
            k = int((~first).sum())
            v = self.robot.data.root_link_lin_vel_b[ids[~first], 0]
            step = float(cfg.cruise_step)
            vx[~first] = torch.clamp(v + (2.0 * torch.rand(k, device=self.device) - 1.0) * step, lo, hi)
        cmd = torch.zeros(n, 3, device=self.device)
        cmd[:, 0] = vx
        self.vel_command_b[ids] = cmd
        self.vel_command_w[ids] = cmd
        self.is_heading_env[ids] = False
        self.is_heading_dash[ids] = False
        self.is_standing_env[ids] = False

    def _update_metrics(self) -> None:
        super()._update_metrics()
        lo, _ = self.cfg.cruise_range
        sel = self.is_cruise_episode & (self.ramp_time_left <= 0.0)
        cmd = self.vel_command_b[:, 0]
        width = (self.cfg.cruise_range[1] - lo) / self.n_cruise_bins
        b = ((cmd - lo) / width).long().clamp(0, self.n_cruise_bins - 1)
        g_y = self.robot.data.projected_gravity_b[:, 1].abs()
        vx = self.robot.data.root_link_lin_vel_b[:, 0]
        bad = g_y + (vx - cmd).abs() / cmd.abs().clamp(min=0.5)
        s = torch.zeros(self.n_cruise_bins, device=self.device).index_add_(0, b[sel], bad[sel])
        c = torch.zeros(self.n_cruise_bins, device=self.device).index_add_(0, b[sel], torch.ones_like(bad[sel]))
        seen = c > 0
        a = float(self.cfg.cruise_ema)
        mean = s / c.clamp(min=1.0)
        self.cruise_badness = torch.where(seen, (1.0 - a) * self.cruise_badness + a * mean, self.cruise_badness)
        self.metrics["cruise_badness_worst"][:] = self.cruise_badness.max()


@dataclass(kw_only=True)
class XTerraSprint6VelocityCommandCfg(XTerraSprint5VelocityCommandCfg):
    """``XTerraSprint5VelocityCommandCfg`` + the cruise lane."""

    rel_cruise_dash: float = 0.0
    """Share of the (non-eval, non-stop) dash episodes that are CRUISE episodes. 0 disables."""
    cruise_range: tuple[float, float] = (4.0, 7.0)
    """Cruise forward command range [m/s]."""
    cruise_bin: float = 0.5
    """Width of the speed bins the first command is drawn from [m/s]."""
    cruise_floor: float = 0.3
    """Share of the first-command probability spread uniformly over the bins."""
    cruise_step: float = 1.0
    """Later resamples: ``v_body + U(+-cruise_step)`` [m/s] (adaptive command scheduling)."""
    cruise_ema: float = 0.02
    """EMA rate of the per-bin badness (per policy step)."""

    def build(self, env: ManagerBasedRlEnv) -> XTerraSprint6VelocityCommand:
        return XTerraSprint6VelocityCommand(self, env)


class TerrainTargetVelocityCommand(CommandTerm):
    """The REWARD-side copy of a velocity command: ``source``'s command with
    ``|cmd_xy|`` clipped to a per-terrain-column speed cap, for the column the
    robot is ON (from its position on the curriculum grid, not the spawn
    column: at 6 m/s a robot crosses a 24 m tile in 4 s).

    The actor keeps observing ``source`` (the stick); no observation reads this
    term, so the deploy contract is untouched. Rewards and curricula that name
    this term pay for the speed the terrain allows: a blind robot driven at a
    full 6 m/s stick into a 15 cm staircase is paid for climbing it at the
    column's cap, not for an impossible 6 m/s, so it learns to slow down when it
    meets the terrain instead of never seeing a fast command there (sprint6:
    stairs only ever saw <= 1 m/s commands; every hardest-stairs sprint-test
    run hit the first riser at the stick's speed). Grid curriculum over (speed
    x terrain), "Extending the speed limit" (literature review #20).

    ``caps`` (cfg) maps sub-terrain names to ``(start, max)`` [m/s]; the live
    caps (``self.caps``, one per column, inf = uncapped) are moved by
    ``curriculums.terrain_target_speed_caps``. Outside curriculum mode (play,
    eval) nothing is capped. Every attribute this term does not define is read
    from ``source`` (``heading_target``, ``launch_time_left``, ...);
    ``yaw_target`` is recomputed against the capped speed.

    Metrics: ``expected_net_dx/dy`` integrate the CAPPED command (what
    ``terrain_levels_tracking`` judges progress against when pointed here) and
    ``clipped`` the share of steps with the stick above the cap.
    """

    cfg: "TerrainTargetVelocityCommandCfg"

    def __init__(self, cfg: "TerrainTargetVelocityCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.asset_name]
        z = lambda: torch.zeros(self.num_envs, device=self.device)  # noqa: E731
        self.metrics["expected_net_dx"] = z()
        self.metrics["expected_net_dy"] = z()
        self.metrics["clipped"] = z()
        self.col = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._grid = None          # (x0, y0, sx, sy, rows, cols) once resolved
        self._grid_done = False
        self.caps: torch.Tensor | None = None
        self.col_names: list[str] = []
        # per-column statistics for the cap curriculum (clipped steps only)
        self.stat_steps: torch.Tensor | None = None
        self.stat_ratio: torch.Tensor | None = None

    # ------------------------------------------------------------------ #
    def __getattr__(self, name: str):
        # Only called for attributes this object does not have: read them from
        # the source term (heading_target, launch_time_left, is_dash_env, ...).
        if name.startswith("__") or name in ("cfg", "_env", "robot"):
            raise AttributeError(name)
        env = self.__dict__.get("_env")
        cfg = self.__dict__.get("cfg")
        if env is None or cfg is None:
            raise AttributeError(name)
        return getattr(env.command_manager.get_term(cfg.source), name)

    @property
    def source_term(self):
        return self._env.command_manager.get_term(self.cfg.source)

    def _resolve_grid(self) -> None:
        if self._grid_done:
            return
        self._grid_done = True
        terrain = getattr(self._env.scene, "terrain", None)
        gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
        if terrain is None or gen is None or not gen.curriculum:
            return
        names = list(gen.sub_terrains.keys())
        unknown = sorted(set(self.cfg.caps) - set(names))
        if unknown:
            raise ValueError(f"caps names {unknown} not in sub_terrains {names}")
        rows, cols = int(gen.num_rows), len(names)
        sx, sy = float(gen.size[0]), float(gen.size[1])
        self._grid = (-0.5 * rows * sx, -0.5 * cols * sy, sx, sy, rows, cols)
        self.col_names = names
        self.caps = torch.full((cols,), float("inf"), device=self.device)
        for name, (start, _hi) in self.cfg.caps.items():
            self.caps[names.index(name)] = float(start)
        self.stat_steps = torch.zeros(cols, device=self.device)
        self.stat_ratio = torch.zeros(cols, device=self.device)

    def current_column(self) -> torch.Tensor:
        """``[B]`` long: curriculum-grid column under the robot (-1 off the grid
        or outside curriculum mode)."""
        self._resolve_grid()
        if self._grid is None:
            return torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        x0, y0, sx, sy, rows, cols = self._grid
        p = self.robot.data.root_link_pos_w
        r = torch.floor((p[:, 0] - x0) / sx).long()
        c = torch.floor((p[:, 1] - y0) / sy).long()
        on = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
        return torch.where(on, c, torch.full_like(c, -1))

    def env_caps(self) -> torch.Tensor:
        """``[B]`` speed cap [m/s] for each env's current column (inf = none)."""
        self.col = self.current_column()
        if self.caps is None:
            return torch.full((self.num_envs,), float("inf"), device=self.device)
        cap = self.caps[self.col.clamp(min=0)]
        return torch.where(self.col >= 0, cap, torch.full_like(cap, float("inf")))

    @property
    def command(self) -> torch.Tensor:
        cmd = self.source_term.command.clone()
        cap = self.env_caps()
        mag = torch.linalg.norm(cmd[:, :2], dim=1)
        scale = torch.where(mag > cap, cap / mag.clamp(min=1e-6), torch.ones_like(mag))
        cmd[:, :2] = cmd[:, :2] * scale.unsqueeze(1)
        return cmd

    @property
    def yaw_target(self) -> torch.Tensor:
        src = self.source_term
        lat = getattr(src.cfg, "lat_acc_max", None)
        raw = src.command[:, 2]
        if lat is None:
            return getattr(src, "yaw_target", raw)
        vx = self.command[:, 0].abs().clamp(min=0.1)
        lim = float(lat) / vx
        return torch.maximum(torch.minimum(raw, lim), -lim)

    # ------------------------------------------------------------------ #
    def _update_metrics(self) -> None:
        src_cmd = self.source_term.command
        cmd = self.command
        yaw = self.robot.data.heading_w
        c, s = torch.cos(yaw), torch.sin(yaw)
        dt = self._env.step_dt
        self.metrics["expected_net_dx"] += (c * cmd[:, 0] - s * cmd[:, 1]) * dt
        self.metrics["expected_net_dy"] += (s * cmd[:, 0] + c * cmd[:, 1]) * dt
        clipped = torch.linalg.norm(src_cmd[:, :2], dim=1) > torch.linalg.norm(cmd[:, :2], dim=1) + 1e-3
        steps = self._env.episode_length_buf.float().clamp(min=1.0)
        self.metrics["clipped"] += (clipped.float() - self.metrics["clipped"]) / steps
        if self.caps is not None and bool(clipped.any()):
            col = self.col[clipped]
            ok = col >= 0
            col = col[ok]
            tgt = torch.linalg.norm(cmd[clipped][ok, :2], dim=1).clamp(min=0.1)
            vx = self.robot.data.root_link_lin_vel_b[clipped][ok, 0]
            ratio = torch.clamp(vx / tgt, min=0.0, max=1.5)
            self.stat_steps.index_add_(0, col, torch.ones_like(ratio))
            self.stat_ratio.index_add_(0, col, ratio)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        pass

    def _update_command(self) -> None:
        pass


@dataclass(kw_only=True)
class TerrainTargetVelocityCommandCfg(CommandTermCfg):
    """Config of :class:`TerrainTargetVelocityCommand` (no ``ranges``: the deploy
    writer and every observation ignore it)."""

    source: str = "twist"
    """The command term the actor observes."""
    asset_name: str = "robot"
    caps: dict[str, tuple[float, float]] = field(default_factory=dict)
    """``{sub_terrain: (start cap, max cap)}`` [m/s]; other columns uncapped."""
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: ManagerBasedRlEnv) -> TerrainTargetVelocityCommand:
        return TerrainTargetVelocityCommand(self, env)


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


# --------------------------------------------------------------------------- #
# Robust7.7: the turn lane and per-lane reward-side speed caps                 #
# --------------------------------------------------------------------------- #
def _lane_index(env: ManagerBasedRlEnv, lane_fracs: tuple[float, ...]) -> torch.Tensor:
    from .domain_randomization import lane_index

    return lane_index(env, lane_fracs)


class XTerraRobustVelocityCommand(XTerraSprint6VelocityCommand):
    """:class:`XTerraSprint6VelocityCommand` plus a **turn lane**.

    On the envs of ``turn_lanes`` (``domain_randomization.lane_index``), every
    dash segment that is not an eval dash, a heading dash or a cruise
    segment carries a yaw command of ``sign * U(turn_min_frac, 1) * envelope``,
    ``envelope = min(lat_acc_max / vx, dash_wz_max)``: a turn at a safe lateral
    acceleration whose sign is redrawn at every resample (yaw steps, the
    stand-in's ``turn`` / ``slalom`` cases at the limit speed). The Speed line
    tracks 4-12 % of a 0.5 rad/s step at top speed; its dashes are 15 %
    straight and 30 % beyond the envelope, so a turn inside it is rare."""

    cfg: "XTerraRobustVelocityCommandCfg"

    def _apply_dash_lane(self, env_ids: torch.Tensor, start: torch.Tensor) -> None:
        super()._apply_dash_lane(env_ids, start)
        cfg = self.cfg
        if not cfg.turn_lanes or env_ids.numel() == 0:
            return
        lane = _lane_index(self._env, tuple(cfg.lane_fracs))
        in_lane = torch.zeros(env_ids.numel(), dtype=torch.bool, device=self.device)
        for k in cfg.turn_lanes:
            in_lane |= lane[env_ids] == int(k)
        sel = in_lane & self.is_dash_env[env_ids] & ~self.is_heading_dash[env_ids]
        sel &= ~self.is_cruise_episode[env_ids] & ~self.is_evaldash_episode[env_ids]
        if cfg.turn_lane_prob:
            # Robust5: a lane may turn only a share of its segments (the payload
            # lane keeps straight dashes, which is what Deva's C runs).
            p = torch.ones(env_ids.numel(), device=self.device)
            for k, pk in cfg.turn_lane_prob.items():
                p = torch.where(lane[env_ids] == int(k), torch.full_like(p, float(pk)), p)
            sel &= torch.rand(env_ids.numel(), device=self.device) < p
        ids = env_ids[sel]
        n = ids.numel()
        if n == 0:
            return
        vx = self.vel_command_b[ids, 0]
        lim = torch.clamp(self.yaw_envelope(vx), max=float(cfg.dash_wz_max))
        lo = float(cfg.turn_min_frac)
        mag = (lo + torch.rand(n, device=self.device) * (1.0 - lo)) * lim
        sign = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        self.vel_command_b[ids, 2] = sign * mag
        self.vel_command_w[ids, 2] = self.vel_command_b[ids, 2]


@dataclass(kw_only=True)
class XTerraRobustVelocityCommandCfg(XTerraSprint6VelocityCommandCfg):
    """``XTerraSprint6VelocityCommandCfg`` + the turn lane."""

    lane_fracs: tuple[float, ...] = (1.0,)
    """Lane shares (``domain_randomization.lane_index``); same tuple everywhere."""
    turn_lanes: tuple[int, ...] = ()
    """Lanes whose dash segments turn inside the yaw envelope."""
    turn_min_frac: float = 0.4
    """Smallest turn, as a share of the envelope."""
    turn_lane_prob: dict[int, float] = field(default_factory=dict)
    """Per lane in ``turn_lanes``: share of its eligible dash segments that
    turn (default 1.0 = every one, the Robust7.7 behaviour)."""

    def build(self, env: ManagerBasedRlEnv) -> XTerraRobustVelocityCommand:
        return XTerraRobustVelocityCommand(self, env)


def upgrade_to_robust_command_cfg(env_cfg, **fields) -> None:
    """Swap the ``twist`` term for :class:`XTerraRobustVelocityCommandCfg` IN
    PLACE, keeping every configured field; ``fields`` set the new ones."""
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    assert type(old) is XTerraSprint6VelocityCommandCfg, type(old)
    env_cfg.commands["twist"] = XTerraRobustVelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in _dc.fields(old)}, **fields)


class LaneTargetVelocityCommand(TerrainTargetVelocityCommand):
    """:class:`TerrainTargetVelocityCommand` with one more cap per LANE: the
    reward-side command of a robustness-lane env is ``min(column cap, lane
    cap)``. The stick (what the actor sees) is untouched, so a robot on grass
    or with a corner payload still gets the full stick, as on the field, but is
    paid only up to the speed its lane has shown it can hold without falling;
    going faster there earns nothing, so the hard worlds do not pay for risk.
    ``curriculums.robust_lanes`` moves the caps (``self.lane_caps``) from the
    same statistics as the column caps (``lane_stat_steps`` / ``lane_stat_ratio``:
    forward speed / capped target on the steps where the lane cap clips)."""

    cfg: "LaneTargetVelocityCommandCfg"

    def __init__(self, cfg: "LaneTargetVelocityCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        n = len(cfg.lane_fracs)
        self.lane_caps = torch.full((n,), float("inf"), device=self.device)
        for k, (start, _hi) in cfg.lane_caps.items():
            self.lane_caps[int(k)] = float(start)
        self.lane_stat_steps = torch.zeros(n, device=self.device)
        self.lane_stat_ratio = torch.zeros(n, device=self.device)

    def env_caps(self) -> torch.Tensor:
        cap = super().env_caps()
        if not self.cfg.lane_caps or not self._env.cfg.scene.terrain or not self._lane_caps_active():
            return cap
        lane = _lane_index(self._env, tuple(self.cfg.lane_fracs))
        return torch.minimum(cap, self.lane_caps[lane])

    def _lane_caps_active(self) -> bool:
        # Training only (curriculum grid): play / eval run uncapped, like the column caps.
        self._resolve_grid()
        return self._grid is not None

    def _update_metrics(self) -> None:
        super()._update_metrics()
        if not self.cfg.lane_caps or not self._lane_caps_active():
            return
        lane = _lane_index(self._env, tuple(self.cfg.lane_fracs))
        lane_cap = self.lane_caps[lane]
        src = torch.linalg.norm(self.source_term.command[:, :2], dim=1)
        sel = src > lane_cap + 1e-3
        if bool(sel.any()):
            tgt = lane_cap[sel].clamp(min=0.1)
            vx = self.robot.data.root_link_lin_vel_b[sel, 0]
            ratio = torch.clamp(vx / tgt, min=0.0, max=1.5)
            self.lane_stat_steps.index_add_(0, lane[sel], torch.ones_like(ratio))
            self.lane_stat_ratio.index_add_(0, lane[sel], ratio)


@dataclass(kw_only=True)
class LaneTargetVelocityCommandCfg(TerrainTargetVelocityCommandCfg):
    """Config of :class:`LaneTargetVelocityCommand`."""

    lane_fracs: tuple[float, ...] = (1.0,)
    """Lane shares (``domain_randomization.lane_index``); same tuple everywhere."""
    lane_caps: dict[int, tuple[float, float]] = field(default_factory=dict)
    """``{lane: (start cap, max cap)}`` [m/s]; other lanes uncapped."""

    def build(self, env: ManagerBasedRlEnv) -> LaneTargetVelocityCommand:
        return LaneTargetVelocityCommand(self, env)
