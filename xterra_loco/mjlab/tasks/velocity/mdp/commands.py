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


def cap_xy_norm(cmd: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
    """``cmd`` [N, 3] with its xy part scaled down so ``||xy|| <= cap`` [N] (inf = no cap);
    direction and yaw kept. Returns a new tensor."""
    mag = torch.linalg.norm(cmd[:, :2], dim=1)
    scale = torch.where(mag > cap, cap / mag.clamp_min(1e-6), torch.ones_like(mag))
    out = cmd.clone()
    out[:, :2] = cmd[:, :2] * scale.unsqueeze(1)
    return out


def dash_profile_value(t: torch.Tensor, goal: torch.Tensor, prof: torch.Tensor, ramp_s: float = 1.0,
                       roll_v: float = 3.0, roll_ramp_s: float = 0.5, roll_hold_s: float = 1.0) -> torch.Tensor:
    """Emitted forward command [N] of a dash ``t`` seconds after its standing start (Phase4-Polish, Codex
    round 37). ``prof`` 0 = step (the goal at once), 1 = standing ramp (0 -> goal over ``ramp_s``), 2 = rolling
    launch (0 -> ``roll_v`` over ``roll_ramp_s``, held ``roll_hold_s``, then -> goal over ``ramp_s``)."""
    ramp = goal * (t / ramp_s).clamp(0.0, 1.0)
    rv = torch.minimum(torch.full_like(goal, float(roll_v)), goal)
    t2 = roll_ramp_s + roll_hold_s
    roll = torch.where(t < roll_ramp_s, rv * (t / roll_ramp_s).clamp(0.0, 1.0),
                       rv + (goal - rv) * ((t - t2) / ramp_s).clamp(0.0, 1.0))
    return torch.where(prof == 1, ramp, torch.where(prof == 2, roll, goal))


LAUNCH_PROFILE_NAMES = ("step", "ramp", "roll")
LAUNCH_METRICS = tuple(
    [f"launch_cnt_{n}" for n in LAUNCH_PROFILE_NAMES] + [f"launch_term_{n}" for n in LAUNCH_PROFILE_NAMES]
    + ["launch_loaded_c_cnt", "launch_loaded_f_cnt", "launch_term_loaded_c", "launch_term_loaded_f",
       "roll_entry_v_sum", "roll_entry_cnt", "dash_v_step_sum", "dash_v_step_cnt"])
"""Per-episode launch telemetry of the dash lane (Codex rounds 37-38): episodes launched and episodes ended by a
termination (not a time-out), by profile and for the loaded ramped launches (c = centred, f = 7 cm forward);
measured forward speed when the rolling launch starts its final ramp; dash speed of the step dashes alone."""


def dash_profile_end(prof: torch.Tensor, ramp_s: float = 1.0, roll_ramp_s: float = 0.5,
                     roll_hold_s: float = 1.0) -> torch.Tensor:
    """Seconds after the start at which the emitted command of :func:`dash_profile_value` reaches the goal."""
    z = torch.zeros(prof.shape, device=prof.device)
    return torch.where(prof == 1, z + ramp_s, torch.where(prof == 2, z + roll_ramp_s + roll_hold_s + ramp_s, z))


class TileExam:
    """Per-tile running sums for the Phase3-Course speed exam, kept on the device (no host sync
    per step). Slot ``row * num_cols + col`` per tile, plus one discard slot at the end for a
    robot off the grid (the flat border) or with a non-finite state: a diverged env never
    reaches a column's sums (Run 1's progress ratio was NaN in 960 of 1000 logged points).

    Columns of :attr:`sums`: ``STEPS`` exposure (robot-steps on the tile), ``CAPPED`` steps
    whose target was capped (``||cmd_xy|| > cap``), ``VPAR`` sum of the along-target speed
    clipped to ``[-cap, cap]`` over those steps, ``CAP`` sum of the cap over them, ``FALLS``.
    """

    STEPS, CAPPED, VPAR, CAP, FALLS = range(5)

    def __init__(self, num_rows: int, num_cols: int, device) -> None:
        self.num_rows, self.num_cols = int(num_rows), int(num_cols)
        self.sums = torch.zeros(self.num_rows * self.num_cols + 1, 5, dtype=torch.float64,
                                device=device)

    def _slot(self, row: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
        ok = (row >= 0) & (col >= 0)
        return torch.where(ok, row * self.num_cols + col,
                           torch.full_like(row, self.num_rows * self.num_cols))

    def add_steps(self, row: torch.Tensor, col: torch.Tensor, capped: torch.Tensor,
                  v_par: torch.Tensor, cap: torch.Tensor) -> None:
        """One step of every robot: ``row`` / ``col`` its tile (-1 = discard), ``capped`` whether
        its target is capped now, ``v_par`` its speed along the target, ``cap`` its tile's cap."""
        track = capped & torch.isfinite(v_par) & torch.isfinite(cap)
        c = torch.where(track, cap, torch.zeros_like(cap))
        v = torch.where(track, torch.maximum(torch.minimum(v_par, c), -c), torch.zeros_like(c))
        vals = torch.stack((torch.ones_like(c), track.to(c.dtype), v, c, torch.zeros_like(c)), dim=1)
        self.sums.index_add_(0, self._slot(row.long(), col.long()), vals.to(self.sums.dtype))

    def add_falls(self, row: torch.Tensor, col: torch.Tensor, fell: torch.Tensor) -> None:
        vals = torch.zeros(row.shape[0], 5, dtype=self.sums.dtype, device=self.sums.device)
        vals[:, self.FALLS] = fell.to(self.sums.dtype)
        self.sums.index_add_(0, self._slot(row.long(), col.long()), vals)

    def column_sums(self, min_rows) -> torch.Tensor:
        """``[num_cols, 5]``: each column's sums over its rows ``>= min_rows[col]``."""
        t = self.sums[:-1].view(self.num_rows, self.num_cols, 5)
        rows = torch.arange(self.num_rows, device=t.device).unsqueeze(1)
        keep = rows >= torch.as_tensor(list(min_rows), device=t.device).unsqueeze(0)
        return (t * keep.unsqueeze(-1).to(t.dtype)).sum(dim=0)

    def reset_columns(self, cols) -> None:
        if len(cols):
            t = self.sums[:-1].view(self.num_rows, self.num_cols, 5)
            t[:, list(cols)] = 0.0


CRUISE_SETTLE_S = 3.5
"""Seconds into a cruise dash from which its speed telemetry counts (the launch is over)."""


def cruise_override(speed: torch.Tensor, pick: torch.Tensor, u: torch.Tensor,
                    cruise_range: tuple[float, float]) -> torch.Tensor:
    """Dash speeds [n] with the ``pick`` ones replaced by ``lo + u (hi - lo)`` of ``cruise_range`` (the cruise
    lane of the dash sampler, Phase4-Cruise)."""
    lo, hi = (float(v) for v in cruise_range)
    return torch.where(pick, lo + u * (hi - lo), speed)


class TwistTargetCommand(CommandTerm):
    """Read-only view of a twist term's ``target_command`` (the command with ||xy|| capped
    per terrain column by ``terrain_target_caps``), for rewards: point a reward's
    ``command_name`` / ``_cmd`` here and it scores against the target while the policy
    still observes the source command. Never resamples; every other attribute
    (``time_since_resample``, ``is_sprint_env``, ...) is the source term's."""

    cfg: "TwistTargetCommandCfg"

    def __init__(self, cfg: "TwistTargetCommandCfg", env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)

    def _source(self):
        return self._env.command_manager.get_term(self.cfg.source)

    @property
    def command(self) -> torch.Tensor:
        return self._source().target_command

    def __getattr__(self, name: str):
        if name.startswith("__") or name in ("cfg", "_env", "metrics"):
            raise AttributeError(name)
        return getattr(self._source(), name)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        pass

    def _update_command(self) -> None:
        pass

    def _update_metrics(self) -> None:
        pass


@dataclass(kw_only=True)
class TwistTargetCommandCfg(CommandTermCfg):
    source: str = "twist"
    resampling_time_range: tuple[float, float] = (1e9, 1e9)

    def build(self, env: ManagerBasedRlEnv) -> TwistTargetCommand:
        return TwistTargetCommand(self, env)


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
        # SPRINT lane: achieved forward speed, summed over sprint steps
        # (mean = sprint_v_sum / sprint_cnt).
        self.metrics["sprint_v_sum"] = z()
        self.metrics["sprint_cnt"] = z()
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
        self.is_sprint_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        # DASH lane (Run 4): envs that hold ONE straight 5-6 m/s command from the standing
        # start of a reset for the whole episode, the way the evaluator runs the 100 m dash.
        # They are sprint envs for every exam (never certify). ``dash_v_sum / dash_cnt`` is
        # their mean forward speed over the first ``dash_window_s`` of the episode: the
        # training-time proxy for the dash time (14799 would read about 5.1).
        self.is_dash_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.dash_time = torch.zeros(self.num_envs, device=self.device)
        self._dash_cmd = torch.zeros(self.num_envs, 3, device=self.device)
        self._resetting = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.metrics["dash_v_sum"] = z()
        self.metrics["dash_cnt"] = z()
        # Phase4-Cruise: dash envs that hold an intermediate speed. Latched at the reset draw, kept through the
        # periodic resamples, and kept OUT of the sprint and dash speed sums (Codex round 49). Their own sums
        # start ``CRUISE_SETTLE_S`` into the episode: commanded speed, speed and |speed - command|.
        self.is_cruise_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for name in ("cruise_cmd_sum", "cruise_v_sum", "cruise_abs_err_sum", "cruise_cnt"):
            self.metrics[name] = z()
        # Launch profiles (Phase4-Polish, Codex round 37; ``cfg.dash_profile_probs``): the dash GOAL stays
        # latched in ``_dash_cmd``; the command the policy observes and the rewards score is the profile's
        # value at ``dash_time`` (0 step, 1 standing ramp, 2 rolling launch). ``_pre_dash`` / ``_pre_valid``:
        # the lane draw made by a reset event (``preselect_dash``) before this term's own reset.
        # ``launch_time``: seconds of EXECUTED control steps since the dash started (0 at the first action;
        # Codex round 38: ``dash_time`` also ticks in the step of the reset itself). ``_launch_case``: the
        # exact payload case of the running episode (the reset events of the NEXT episode overwrite
        # ``env._xt_full_case`` before this term is reset).
        self.dash_profile = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._pre_dash = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._pre_prof = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._pre_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.launch_time = torch.zeros(self.num_envs, device=self.device)
        self._launch_start = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._launch_fresh = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Pooled launch statistics since the start of the run (Codex round 39; the per-episode metrics only
        # describe episodes that ENDED): [profile step / ramp / roll] x [load other / centred / x +7 cm] x
        # [launched, ended by a termination, reached the rolling entry, sum of the entry speed], and the
        # step dashes' [speed sum, tick count] over the dash window.
        self.launch_pool = torch.zeros(3, 3, 4, dtype=torch.float64, device=self.device)
        self.dash_step_pool = torch.zeros(2, dtype=torch.float64, device=self.device)
        self._launch_case = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        if self._launch_profiles():
            for k in LAUNCH_METRICS:
                self.metrics[k] = z()
        # Course speed exam (terrain_target_caps): per-tile sums, built on the first step.
        self.tile_exam: TileExam | None = None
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

    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        """Episode reset: marks ``env_ids`` so :meth:`_resample_lanes` can tell a reset (the
        dash lane is drawn; the robot stands still) from the periodic resample (a dash env
        keeps its command). Everything else is the stock reset."""
        if isinstance(env_ids, torch.Tensor):
            self._resetting[env_ids] = True
            self.dash_time[env_ids] = 0.0
            self._log_launch_ends(env_ids)          # before the stock reset logs and zeroes the metrics
            self.launch_time[env_ids] = 0.0
            self._launch_start[env_ids] = int(getattr(self._env, "common_step_counter", 0))
            self._launch_fresh[env_ids] = True
        try:
            return super().reset(env_ids)
        finally:
            if isinstance(env_ids, torch.Tensor):
                self._resetting[env_ids] = False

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
        self._straighten_fast(env_ids)
        self._apply_terrain_speed_caps(env_ids)

    def _straighten_fast(self, env_ids: torch.Tensor) -> None:
        """``straight_above_vx`` (Phase4-Track): a forward command at or above it carries no
        lateral command. The PS asks for lateral tracking at low speed; fixed-axis wheels
        cannot roll sideways, so a sidestep on top of a 5 m/s run is not a command an operator
        gives. Yaw is untouched (it is bounded by ``turn_accel_budget``). 0 (default) = off."""
        thr = float(getattr(self.cfg, "straight_above_vx", 0.0) or 0.0)
        if thr <= 0.0 or env_ids.numel() == 0:
            return
        ids = env_ids[self.vel_command_b[env_ids, 0].abs() >= thr]
        self.vel_command_b[ids, 1] = 0.0
        self.vel_command_w[ids, 1] = 0.0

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

    def _target_cap_table(self) -> torch.Tensor | None:
        """Per-column ``||target_xy||`` cap [n_cols] (inf = none) from
        ``cfg.terrain_target_caps``, or None (no caps / not curriculum mode)."""
        caps = getattr(self.cfg, "terrain_target_caps", None) or {}
        if not caps:
            return None
        if getattr(self, "_tgt_table", None) is not None:
            return self._tgt_table
        terrain = getattr(self._env.scene, "terrain", None)
        gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
        if terrain is None or gen is None or not gen.curriculum:
            return None
        names = list(gen.sub_terrains.keys())
        unknown = sorted(set(caps) - set(names))
        if unknown:
            raise ValueError(f"terrain_target_caps names {unknown} not in sub_terrains {names}")
        table = torch.full((len(names),), float("inf"), device=self.device)
        for name, cap in caps.items():
            table[names.index(name)] = float(cap)
        self._tgt_table = table
        return table

    def _tile_grid(self) -> tuple[int, int, float, float] | None:
        """``(num_rows, num_cols, size_x, size_y)`` of the curriculum terrain grid, or None."""
        grid = getattr(self, "_tile_grid_cache", None)
        if grid is not None:
            return grid
        terrain = getattr(self._env.scene, "terrain", None)
        gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
        origins = getattr(terrain, "terrain_origins", None)
        if terrain is None or gen is None or not gen.curriculum or origins is None:
            return None
        grid = (int(origins.shape[0]), int(origins.shape[1]), float(gen.size[0]), float(gen.size[1]))
        self._tile_grid_cache = grid
        return grid

    def current_tiles(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``(row, col)`` [N] long of the tile under each robot's base, -1 off the grid (the flat
        border) or for a non-finite position; None outside curriculum mode. mjlab centres the grid
        on the world origin: tile ``(r, c)`` spans ``x in -R*sx/2 + [r, r+1)*sx`` and
        ``y in -C*sy/2 + [c, c+1)*sy``; column ``c`` is sub-terrain ``c``."""
        grid = self._tile_grid()
        if grid is None:
            return None
        n_rows, n_cols, sx, sy = grid
        xy = self.robot.data.root_link_pos_w[:, :2]
        fr = torch.floor(xy[:, 0] / sx + 0.5 * n_rows)
        fc = torch.floor(xy[:, 1] / sy + 0.5 * n_cols)
        ok = (torch.isfinite(fr) & torch.isfinite(fc) & (fr >= 0) & (fr < n_rows)
              & (fc >= 0) & (fc < n_cols))
        off = torch.full_like(fr, -1.0)
        return torch.where(ok, fr, off).long(), torch.where(ok, fc, off).long()

    def _target_caps_now(self) -> torch.Tensor | None:
        """[N] ``||target_xy||`` cap now: the tighter of the cap of the tile under each robot
        (``terrain_target_caps``; inf off the grid and on uncapped tiles) and the turn cap
        ``turn_accel_budget / |wz_cmd|`` (inf when not turning). None when neither is set."""
        cap = None
        table = self._target_cap_table()
        tiles = self.current_tiles() if table is not None else None
        if tiles is not None:
            col = tiles[1]
            c = table[col.clamp_min(0)]
            cap = torch.where(col >= 0, c, torch.full_like(c, float("inf")))
        budget = float(getattr(self.cfg, "turn_accel_budget", 0.0) or 0.0)
        if budget > 0.0:
            # Slow to turn (Run 3): centripetal acceleration ||v_xy|| * |wz| <= budget, so a
            # saturated 1 rad/s operator command at 3 m/s pays for the 1 m/s that fits the corridor.
            wz = self.vel_command_b[:, 2].abs()
            turn = torch.where(wz > 1e-6, budget / wz.clamp_min(1e-6),
                               torch.full_like(wz, float("inf")))
            cap = turn if cap is None else torch.minimum(cap, turn)
        if cap is not None and getattr(self.cfg, "dash_full_target", False):
            cap = torch.where(self.is_dash_env, torch.full_like(cap, float("inf")), cap)
        return cap

    @property
    def target_command(self) -> torch.Tensor:
        """The command the rewards and the terrain curriculum score against: ``command``
        with ||xy|| capped by the tile UNDER the robot (``terrain_target_caps``), not the
        tile it spawned on (Run 1: a 5 m/s sprinter crosses ~6 tiles of 24 m per episode).
        Equal to ``command`` without caps (and in play/eval)."""
        cap = self._target_caps_now()
        if cap is None:
            return self.vel_command_b
        return cap_xy_norm(self.vel_command_b, cap)

    @property
    def target_capped(self) -> torch.Tensor:
        """[N] bool: the target is below the command right now (``||cmd_xy||`` over the cap of
        the tile under the robot). All False without caps."""
        cap = self._target_caps_now()
        if cap is None:
            return torch.zeros(self.vel_command_b.shape[0], dtype=torch.bool,
                               device=self.vel_command_b.device)
        return torch.linalg.norm(self.vel_command_b[:, :2], dim=1) > cap

    def _update_tile_exam(self, cap: torch.Tensor, tgt: torch.Tensor, v_xy: torch.Tensor,
                          capped: torch.Tensor) -> None:
        """Per-step exposure and capped tracking per tile, for ``terrain_target_caps_from_falls``."""
        tiles = self.current_tiles()
        grid = self._tile_grid()
        if tiles is None or grid is None:
            return
        if self.tile_exam is None:
            self.tile_exam = TileExam(grid[0], grid[1], device=self.device)
        settle = float(getattr(self.cfg, "band_settle_s", 0.0))
        t_xy = tgt[:, :2]
        v_par = (v_xy * t_xy).sum(dim=1) / torch.linalg.norm(t_xy, dim=1).clamp_min(1e-6)
        lag = float(self._env.step_dt)        # the clock has ticked: judge the executed step by its own tick
        rows = self.exam_rows(tiles[0])
        self.tile_exam.add_steps(rows, tiles[1],
                                 capped & (self.time_since_resample >= settle) & ~self.launch_mask(settle, lag),
                                 v_par, cap)

    def exam_rows(self, rows: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Tile rows for the tile exam; -1 (discard) for dash envs when ``dash_full_target`` is set
        (Codex round 23: full-target dashes must not shift the ordinary caps' exposure or falls)."""
        if self._launch_profiles():
            # Codex round 38: the ticks (and falls) of a ramped / rolling launch stay out of the tile exam,
            # whose flat column is the reference hazard of ``terrain_target_caps_from_falls``.
            # ``env_ids`` None = the per-step exposure (called after the clock ticked: lag one step);
            # with ``env_ids`` = falls, read before the clock ticks. Both use the action's tick (round 39).
            lag = float(self._env.step_dt) if env_ids is None else 0.0
            lm = self.launch_mask(float(getattr(self.cfg, "dash_launch_exam_after_s", 1.0)), lag)
            lm = lm if env_ids is None else lm[env_ids]
            rows = torch.where(lm, torch.full_like(rows, -1), rows)
        if not getattr(self.cfg, "dash_full_target", False):
            return rows
        dash = self.is_dash_env if env_ids is None else self.is_dash_env[env_ids]
        return torch.where(dash, torch.full_like(rows, -1), rows)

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

    def _launch_profiles(self) -> tuple[float, ...]:
        """``cfg.dash_profile_probs`` as a tuple; empty = every dash is a step (the lineage's dash lane)."""
        return tuple(float(p) for p in (getattr(self.cfg, "dash_profile_probs", ()) or ()))

    def _profile_args(self) -> dict[str, float]:
        c = self.cfg
        return {"ramp_s": float(c.dash_ramp_s), "roll_ramp_s": float(c.dash_roll_ramp_s),
                "roll_hold_s": float(c.dash_roll_hold_s)}

    @property
    def launch_goal_vx(self) -> torch.Tensor:
        """[N] the forward GOAL: a dash env's latched goal, otherwise the current forward command."""
        return torch.where(self.is_dash_env, self._dash_cmd[:, 0], self.vel_command_b[:, 0])

    @property
    def launch_ramp_end_s(self) -> torch.Tensor:
        """[N] seconds after the episode start at which a dash env's emitted command reaches its goal
        (0 for step dashes and for every other env)."""
        end = dash_profile_end(self.dash_profile, **self._profile_args())
        return torch.where(self.is_dash_env, end, torch.zeros_like(end))

    @property
    def launch_shaped(self) -> torch.Tensor:
        """[N] bool: a dash whose command is shaped (standing ramp or rolling launch)."""
        return self.is_dash_env & (self.dash_profile > 0)

    def launch_mask(self, after_s: float = 0.0, lag_s: float = 0.0) -> torch.Tensor:
        """[N] bool: a shaped dash still inside its launch (the ramp plus ``after_s`` seconds). ``lag_s`` =
        one control step when asked AFTER the clock ticked, to judge the step that was just executed by the
        tick its action was taken at (Codex round 39: exposure and falls use the same tick)."""
        return self.launch_shaped & (self.launch_time - float(lag_s) < self.launch_ramp_end_s + float(after_s))

    @staticmethod
    def _load_class(case: torch.Tensor) -> torch.Tensor:
        """Exact payload case -> load class of the launch statistics: 1 centred, 2 x +7 cm, 0 anything else."""
        return torch.where(case == 0, torch.ones_like(case), torch.where(case == 1, 2 * torch.ones_like(case),
                                                                         torch.zeros_like(case)))

    def _pool_add(self, col: int, mask: torch.Tensor, values: torch.Tensor | None = None) -> None:
        ids = mask.nonzero(as_tuple=False).flatten()
        if ids.numel() == 0:
            return
        v = torch.ones(ids.numel(), dtype=torch.float64, device=self.device) if values is None \
            else values[ids].to(torch.float64)
        self.launch_pool[:, :, col].index_put_((self.dash_profile[ids], self._load_class(self._launch_case[ids])),
                                               v, accumulate=True)

    def _log_launch_ends(self, env_ids: torch.Tensor) -> None:
        """Episodes of ``env_ids`` are ending: count the ones a termination ended, by profile and load."""
        if not self._launch_profiles():
            return
        tm = getattr(self._env, "termination_manager", None)
        term = getattr(tm, "terminated", None)
        if term is None or term.shape[0] != self.num_envs:
            return
        bad = term[env_ids] & self.is_dash_env[env_ids]
        prof, case = self.dash_profile[env_ids], self._launch_case[env_ids]
        for k, name in enumerate(LAUNCH_PROFILE_NAMES):
            self.metrics[f"launch_term_{name}"][env_ids] = (bad & (prof == k)).float()
        self.metrics["launch_term_loaded_c"][env_ids] = (bad & (prof > 0) & (case == 0)).float()
        self.metrics["launch_term_loaded_f"][env_ids] = (bad & (prof > 0) & (case == 1)).float()
        ended = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        ended[env_ids] = bad
        self._pool_add(1, ended)

    def _draw_dash(self, env_ids: torch.Tensor) -> torch.Tensor:
        """[len(env_ids)] bool: the dash lane's draw for envs that are resetting (fraction per spawn
        column, ``env._xt_force_dash``, ``dash_terrains``)."""
        frac = float(getattr(self.cfg, "rel_dash_envs", 0.0) or 0.0)
        names = tuple(getattr(self.cfg, "dash_terrains", ("flat",)) or ())
        by_terrain = dict(getattr(self.cfg, "dash_frac_by_terrain", None) or {})
        p = torch.full((env_ids.numel(),), frac, device=self.device)
        gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
        if by_terrain and gen is not None and gen.curriculum:
            cols = self._env.scene.terrain.terrain_types[env_ids].long()
            for i, name in enumerate(gen.sub_terrains.keys()):
                if name in by_terrain:
                    p = torch.where(cols == i, torch.full_like(p, float(by_terrain[name])), p)
        u = torch.rand(env_ids.numel(), device=self.device)
        force = getattr(self._env, "_xt_force_dash", None)
        forced = force[env_ids] if force is not None else torch.zeros_like(u, dtype=torch.bool)
        return ((u <= p) | forced) & self._sprint_terrain_mask(env_ids, names)

    def preselect_dash(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Draw the dash lane and the launch profile of ``env_ids`` NOW (a reset event calls this before
        the payload is settled; reset events run before this term's own reset, which then uses the draw).
        Returns [len(env_ids)] long: -1 = not a dash, else the profile (0 step, 1 standing ramp, 2 rolling)."""
        env_ids = env_ids.to(self.device, dtype=torch.long)
        probs = self._launch_profiles()
        draw = self._draw_dash(env_ids)
        if probs and env_ids.numel():
            w = torch.tensor(probs, device=self.device)
            prof = torch.multinomial(w, env_ids.numel(), replacement=True)
        else:
            prof = torch.zeros(env_ids.numel(), dtype=torch.long, device=self.device)
        self._pre_dash[env_ids] = draw
        self._pre_prof[env_ids] = torch.where(draw, prof, torch.zeros_like(prof))
        self._pre_valid[env_ids] = True
        return torch.where(draw, prof, torch.full_like(prof, -1))

    def _emit_dash(self, ids: torch.Tensor) -> None:
        """Write the emitted command of dash envs ``ids``: the goal shaped by the env's launch profile."""
        if ids.numel() == 0:
            return
        v = dash_profile_value(self.launch_time[ids], self._dash_cmd[ids, 0], self.dash_profile[ids],
                               roll_v=float(self.cfg.dash_roll_v), **self._profile_args())
        self.vel_command_b[ids] = self._dash_cmd[ids]
        self.vel_command_b[ids, 0] = v
        self.vel_command_w[ids] = self.vel_command_b[ids]

    def _update_command(self) -> None:
        super()._update_command()
        if self._launch_profiles():
            # Ramped / rolling dashes: the emitted command follows the profile every step, then the spawn
            # column's speed cap as at a resample (step dashes keep the command set at the resample).
            ids = (self.is_dash_env & (self.dash_profile > 0)).nonzero(as_tuple=False).flatten()
            if ids.numel():
                self._emit_dash(ids)
                self._apply_terrain_speed_caps(ids)
        # Heading envs rewrite the yaw command every step (clipped to the cfg
        # range only), so the per-column yaw cap must be re-applied here.
        table = self._terrain_cap_table()
        if table is None:
            return
        ycap = table[self._env.scene.terrain.terrain_types.long(), 1]
        if torch.isfinite(ycap).any():
            self.vel_command_b[:, 2] = torch.clamp(self.vel_command_b[:, 2], -ycap, ycap)

    def _sprint_terrain_mask(self, env_ids: torch.Tensor,
                             names: tuple[str, ...] | None = None) -> torch.Tensor:
        """``[len(env_ids)]`` bool: env spawned on one of ``names`` (default
        ``cfg.sprint_terrains``). All-true when no names are given or outside curriculum
        mode (play/eval: random tiles, no column meaning)."""
        if names is None:
            names = tuple(getattr(self.cfg, "sprint_terrains", ()) or ())
        names = tuple(names)
        terrain = getattr(self._env.scene, "terrain", None)
        gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
        if not names or terrain is None or gen is None or not gen.curriculum:
            return torch.ones(env_ids.numel(), dtype=torch.bool, device=self.device)
        cols = list(gen.sub_terrains.keys())
        unknown = sorted(set(names) - set(cols))
        if unknown:
            raise ValueError(f"sprint_terrains {unknown} not in sub_terrains {cols}")
        allowed = torch.tensor([cols.index(nm) for nm in names], device=self.device)
        return torch.isin(terrain.terrain_types[env_ids].long(), allowed)

    def _sprint_turns(self, ids: torch.Tensor) -> None:
        """Give ``sprint_turn_frac`` of the sprint envs ``ids`` a yaw rate ``+-U(sprint_turn_wz)``
        (Run 3). With ``turn_accel_budget`` the target speed of the sharper ones drops below the
        sprint floor, so the lane also teaches braking from 3.5-6 m/s into a turn, as the course
        operator asks at the corridor. 0 (default) keeps the lane straight."""
        frac = float(getattr(self.cfg, "sprint_turn_frac", 0.0) or 0.0)
        if frac <= 0.0 or ids.numel() == 0:
            return
        m = ids.numel()
        dev = self.vel_command_b.device
        lo, hi = (float(v) for v in self.cfg.sprint_turn_wz)
        turn = torch.rand(m, device=dev) < frac
        mag = lo + torch.rand(m, device=dev) * (hi - lo)
        sign = torch.where(torch.rand(m, device=dev) < 0.5, -1.0, 1.0)
        self.vel_command_b[ids, 2] = torch.where(turn, sign * mag, self.vel_command_b[ids, 2])

    def _fixed_dash_speed(self, ids: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        lo, hi = (float(v) for v in self.cfg.dash_range)
        return lo + u * (hi - lo)

    def _dash_lane(self, env_ids: torch.Tensor) -> None:
        """Run 4: at an episode reset, ``rel_dash_envs`` of the envs spawned on
        ``dash_terrains`` draw ``(U(dash_range), 0, 0)`` and hold it until the episode ends;
        on a periodic resample a dash env gets its command back. Dash envs are sprint envs
        (excluded from every exam, counted by the sprint metric) and never standing, heading
        or world-frame envs, so nothing rewrites their command. 0 (default) disables."""
        frac = float(getattr(self.cfg, "rel_dash_envs", 0.0) or 0.0)
        if frac <= 0.0 or env_ids.numel() == 0:
            return
        resetting = self._resetting[env_ids]
        hold = self.is_dash_env[env_ids] & ~resetting
        self.is_cruise_env[env_ids[resetting]] = False            # redrawn below with the dash
        profiles = bool(self._launch_profiles())
        if profiles:
            # Phase4-Polish: the draw (and the launch profile) was made by a reset event so that the payload
            # could follow the cohort; envs no event drew for are drawn here. A draw is used once.
            need = env_ids[resetting & ~self._pre_valid[env_ids]]
            if need.numel():
                self.preselect_dash(need)
            draw = resetting & self._pre_dash[env_ids]
            rs = env_ids[resetting]
            self.dash_profile[rs] = self._pre_prof[rs]      # the running profile changes only here
            self._pre_valid[rs] = False
        else:
            draw = resetting & self._draw_dash(env_ids)
        self.is_dash_env[env_ids] = hold | draw
        new = env_ids[draw]
        if new.numel() > 0:
            band = float(getattr(self.cfg, "dash_cap_band", 0.0) or 0.0)
            u = torch.rand(new.numel(), device=self.device)
            self._dash_cmd[new] = 0.0
            if band > 0.0:
                # Phase4-Track: the top ``band`` of the CURRENT forward cap, so the dash follows
                # the speed curriculum instead of a fixed range.
                cap = self._axis_caps()[0][new]
                self._dash_cmd[new, 0] = cap * (1.0 - band * u)
                pure = getattr(self._env, "_xt_pure", None)
                if pure is not None:                         # Stab5 sprint rehearsal: the full dash range
                    pr = pure[new]
                    self._dash_cmd[new, 0] = torch.where(pr, self._fixed_dash_speed(new, u), self._dash_cmd[new, 0])
            else:
                self._dash_cmd[new, 0] = self._fixed_dash_speed(new, u)
            cruise = float(getattr(self.cfg, "dash_cruise_frac", 0.0) or 0.0)
            if cruise > 0.0:
                # Phase4-Cruise: this share of the dashes holds an intermediate speed for the whole episode
                pick = torch.rand(new.numel(), device=self.device) < cruise
                self.is_cruise_env[new] = pick
                self._dash_cmd[new, 0] = cruise_override(
                    self._dash_cmd[new, 0], pick, torch.rand(new.numel(), device=self.device),
                    self.cfg.dash_cruise_range)
            self.dash_time[new] = 0.0
        ids = env_ids[hold | draw]
        if ids.numel() == 0:
            return
        self.vel_command_b[ids] = self._dash_cmd[ids]
        self.vel_command_w[ids] = self._dash_cmd[ids]
        if profiles:
            # a periodic resample of a dash leaves its launch phase and timer alone (Codex round 37)
            self._emit_dash(ids)
        self.is_sprint_env[ids] = True
        self.is_standing_env[ids] = False
        self.is_heading_env[ids] = False
        self.is_world_env[ids] = False

    def _resample_lanes(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        # A held ramped / rolling dash keeps its resample clock, so ``heading_hold`` keeps the heading reference
        # of the launch through the 4.5 s resamples (Codex round 39). Step dashes and every other env: the
        # lineage's timing.
        held = self.launch_shaped[env_ids] & ~self._resetting[env_ids]
        self.time_since_resample[env_ids[~held]] = 0.0
        if env_ids.numel() == 0:
            return
        caps = self._axis_caps()
        n = env_ids.numel()

        # ---- sprint lane ----
        # A fixed share of envs on the sprint terrains is commanded STRAIGHT
        # AHEAD at a speed drawn from ``sprint_range``, independent of the
        # speed cap. The speed exam cannot raise the cap past what rolling
        # tracks (|err| < 0.35 m/s at ~3.9 m/s is physically out of reach), so
        # without this lane the policy never sees 4-6 m/s commands and has no
        # reason to find leg propulsion. Sprint envs never certify.
        self.is_sprint_env[env_ids] = False
        sp_frac = float(getattr(self.cfg, "rel_sprint_envs", 0.0))
        if sp_frac > 0.0:
            sel = torch.rand(n, device=self.device) <= sp_frac
            sel &= ~self.is_standing_env[env_ids] & ~self.is_heading_env[env_ids]
            sel &= self._sprint_terrain_mask(env_ids)
            ids = env_ids[sel]
            if ids.numel() > 0:
                lo, hi = (float(v) for v in self.cfg.sprint_range)
                self.vel_command_b[ids, 0] = lo + torch.rand(ids.numel(), device=self.device) * (hi - lo)
                self.vel_command_b[ids, 1] = 0.0
                self.vel_command_b[ids, 2] = 0.0
                self._sprint_turns(ids)
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_sprint_env[ids] = True

        # ---- dash lane (Run 4): after the sprint lane, before the lanes that exclude sprint envs
        self._dash_lane(env_ids)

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
            sel &= ~self.is_sprint_env[env_ids]  # lanes are disjoint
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
            sel &= ~self.is_atcap_env[env_ids] & ~self.is_sprint_env[env_ids]  # lanes are disjoint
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
            sel &= ~self.is_sprint_env[env_ids]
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
        cap = self._target_caps_now()  # None without terrain_target_caps
        tgt = self.vel_command_b if cap is None else cap_xy_norm(self.vel_command_b, cap)
        vx, vy = tgt[:, 0], tgt[:, 1]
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
        # Steps on a tile whose target is capped (Course) score neither the sprint metric nor
        # the speed exam: there the robot is asked to go slower than its observed command.
        capped = (torch.zeros_like(moving) if cap is None
                  else torch.linalg.norm(cmd_xy, dim=1) > cap)
        sprint_now = self.is_sprint_env & ~capped & ~self.is_cruise_env
        self.metrics["sprint_v_sum"] += torch.where(sprint_now, v_xy[:, 0], zero)
        self.metrics["sprint_cnt"] += sprint_now.float()
        # DASH lane: mean forward speed over the first ``dash_window_s`` of the episode, from
        # the standing start (the evaluator's 100 m dash; 18 s at 5.1 m/s is ~92 m).
        self.dash_time += dt
        win = float(getattr(self.cfg, "dash_window_s", 18.0))
        in_win = self.is_dash_env & ~self.is_cruise_env & (self.dash_time <= win)
        self.metrics["dash_v_sum"] += torch.where(in_win, v_xy[:, 0], zero)
        self.metrics["dash_cnt"] += in_win.float()
        cruising = self.is_dash_env & self.is_cruise_env & ~capped & (self.dash_time >= CRUISE_SETTLE_S)
        self.metrics["cruise_cmd_sum"] += torch.where(cruising, cmd_xy[:, 0], zero)
        self.metrics["cruise_v_sum"] += torch.where(cruising, v_xy[:, 0], zero)
        self.metrics["cruise_abs_err_sum"] += torch.where(cruising, (v_xy[:, 0] - cmd_xy[:, 0]).abs(), zero)
        self.metrics["cruise_cnt"] += cruising.float()
        if self._launch_profiles():
            # Launch clock: executed control steps since the dash started (0 in the step of the reset).
            # Elapsed integer ticks since the reset (Codex round 39), not a float accumulator.
            ticks = (int(getattr(self._env, "common_step_counter", 0)) - self._launch_start).clamp_min(0)
            self.launch_time = ticks.to(self.launch_time.dtype) * dt
            first = self.is_dash_env & self._launch_fresh
            self._launch_fresh[:] = False
            # Launch telemetry (Codex rounds 37-38): one count per episode by profile, loaded ramped launches
            # by exact case (0 centred, 1 x +7 cm), the measured forward speed when the rolling launch starts
            # its final ramp (tick 75 with the default profile), and the dash speed of the step dashes alone
            # (the number comparable with earlier runs of this lineage).
            prof = self.dash_profile
            case = getattr(self._env, "_xt_full_case", None)
            if case is not None and case.shape[0] == self.num_envs:
                self._launch_case = torch.where(first, case, self._launch_case)
            else:
                self._launch_case = torch.where(first, torch.full_like(self._launch_case, -1), self._launch_case)
            for k, name in enumerate(LAUNCH_PROFILE_NAMES):
                self.metrics[f"launch_cnt_{name}"] += (first & (prof == k)).float()
            self.metrics["launch_loaded_c_cnt"] += (first & (prof > 0) & (self._launch_case == 0)).float()
            self.metrics["launch_loaded_f_cnt"] += (first & (prof > 0) & (self._launch_case == 1)).float()
            t2 = float(self.cfg.dash_roll_ramp_s) + float(self.cfg.dash_roll_hold_s)
            entry = (self.is_dash_env & (prof == 2) & (self.launch_time >= t2 - 0.5 * dt)
                     & (self.launch_time < t2 + 0.5 * dt))
            self.metrics["roll_entry_v_sum"] += torch.where(entry, v_xy[:, 0], zero)
            self.metrics["roll_entry_cnt"] += entry.float()
            step_win = in_win & (prof == 0)
            self.metrics["dash_v_step_sum"] += torch.where(step_win, v_xy[:, 0], zero)
            self.metrics["dash_v_step_cnt"] += step_win.float()
            self._pool_add(0, first)
            self._pool_add(2, entry)
            self._pool_add(3, entry, v_xy[:, 0])
            self.dash_step_pool[0] += v_xy[step_win, 0].to(torch.float64).sum()
            self.dash_step_pool[1] += float(step_win.sum())
        # Per-axis band accumulation. The 0.5 floor keeps the band away from
        # near-zero commands, where a relative error is meaningless. Probe envs
        # are excluded everywhere: they are commanded beyond their cap, so
        # scoring them would keep the gate shut.
        cap_x, cap_y, cap_yaw = self._axis_caps()
        self.time_since_resample += dt
        settle = float(getattr(self.cfg, "band_settle_s", 0.0))
        # Shaped dashes: the exams also wait for the end of the ramp plus the settle time. The resample
        # clock itself is left alone: ``heading_hold`` re-takes its reference when it reads ~0 (Codex r38).
        certifies = (~self.is_probe_env & ~self.is_sprint_env & ~capped
                     & (self.time_since_resample >= settle) & ~self.launch_mask(settle))
        if cap is not None:
            self._update_tile_exam(cap, tgt, v_xy, capped)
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
    rel_sprint_envs: float = 0.0
    """Fraction of eligible envs (non-standing, non-heading, spawned on
    ``sprint_terrains``) commanded straight ahead at a speed uniform on
    ``sprint_range``, INDEPENDENT of the speed cap. They train normally but
    never certify (like probe envs). 0.0 disables the lane."""
    sprint_range: tuple[float, float] = (3.5, 6.0)
    """Forward command range [m/s] of the sprint lane."""
    sprint_terrains: tuple[str, ...] = ("flat",)
    """Sub-terrain names whose envs may be sprint envs (curriculum mode)."""
    terrain_speed_caps: dict[str, float] = field(default_factory=dict)
    """``{sub_terrain name: max ||cmd_xy||}``, applied after every lane in
    curriculum mode. Empty (default) caps nothing."""
    terrain_yaw_caps: dict[str, float] = field(default_factory=dict)
    """``{sub_terrain name: max |wz|}`` [rad/s], same mechanism."""
    terrain_target_caps: dict[str, float] = field(default_factory=dict)
    """``{sub_terrain name: max ||target_xy||}``: caps :attr:`XTerraVelocityCommand.
    target_command` (rewards via :class:`TwistTargetCommand`, terrain exam), NOT the
    observed command. Empty (default) = target is the command."""
    turn_accel_budget: float = 0.0
    """[m/s^2] Caps the TARGET (not the observed command) at ``||v_xy|| <= budget / |wz_cmd|``,
    together with ``terrain_target_caps`` (the tighter wins). 0 (default) disables."""
    sprint_turn_frac: float = 0.0
    """Fraction of sprint envs commanded a yaw rate ``+-U(sprint_turn_wz)``. 0 = straight."""
    sprint_turn_wz: tuple[float, float] = (0.0, 1.0)
    """|wz| range [rad/s] of the turning sprint envs."""
    rel_dash_envs: float = 0.0
    """Fraction of the envs spawned on ``dash_terrains`` that, at each episode reset, hold ONE
    straight command ``(U(dash_range), 0, 0)`` for the whole episode (Run 4). 0 = off."""
    dash_range: tuple[float, float] = (5.0, 6.0)
    dash_cruise_frac: float = 0.0
    """Phase4-Cruise: share of the dash envs that hold ``U(dash_cruise_range)`` instead (0 = off). Stab2-250
    overshoots forward commands between 4 and 5.5 m/s (4.5 -> 5.43) because training never held one."""
    dash_cruise_range: tuple[float, float] = (3.5, 5.5)
    """Forward command range [m/s] of the dash lane."""
    dash_terrains: tuple[str, ...] = ("flat",)
    """Sub-terrain names whose envs may be dash envs (curriculum mode)."""
    dash_window_s: float = 18.0
    """Seconds after the reset over which ``dash_v_sum`` / ``dash_cnt`` accumulate."""
    dash_cap_band: float = 0.0
    """> 0 (Phase4-Track): dash envs draw ``U((1 - band) * cap_x, cap_x)`` from the CURRENT
    forward cap instead of ``dash_range``. 0 (default) = ``dash_range``."""
    straight_above_vx: float = 0.0
    """[m/s] A forward command at or above this carries no lateral command (Phase4-Track).
    0 (default) = off."""
    dash_full_target: bool = False
    """Phase4-Stab3 (Codex round 22): dash envs are exempt from ``terrain_target_caps`` (their reward
    target is the full dash command on every tile). False (default) = caps apply to dashes too."""
    dash_frac_by_terrain: dict[str, float] = field(default_factory=dict)
    """``{sub_terrain name: fraction}`` overriding ``rel_dash_envs`` per spawn column (names must also
    be in ``dash_terrains``). Envs flagged ``env._xt_force_dash`` by a reset event always dash.
    Empty (default) = ``rel_dash_envs`` everywhere."""
    dash_profile_probs: tuple[float, ...] = ()
    """Phase4-Polish (Codex round 37): probabilities of the dash LAUNCH PROFILES (step, standing ramp,
    rolling launch). The dash goal stays ``U(dash_range)``; the command the policy observes follows
    :func:`dash_profile_value`. Empty (default) = every dash is a step."""
    dash_ramp_s: float = 1.0
    """[s] Ramp to the dash goal (standing ramp, and the last leg of the rolling launch)."""
    dash_roll_v: float = 3.0
    """[m/s] Rolling speed held before the final ramp of the rolling launch."""
    dash_roll_ramp_s: float = 0.5
    """[s] Ramp from standing to ``dash_roll_v``."""
    dash_roll_hold_s: float = 1.0
    """[s] Hold at ``dash_roll_v`` before the final ramp."""
    dash_launch_exam_after_s: float = 1.0
    """[s] After the ramp of a shaped dash ends, its steps and falls stay out of the tile exam this long."""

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
