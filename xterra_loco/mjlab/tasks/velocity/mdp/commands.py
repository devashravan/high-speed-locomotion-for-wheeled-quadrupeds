"""Base-pose (height / pitch / roll) command generator.

Extends the task command interface from the 3-D velocity command to a 6-D
``[v_x, v_y, ω_z, h, pitch, roll]`` command WITHOUT widening the velocity
command tensor: the pose triplet is a separate command term (``base_pose``)
with its own observation term, so the HIM obs contract (``command`` first,
3-dim) and the estimator's command-drop slice stay untouched.
"""

from __future__ import annotations

import math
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


@dataclass(frozen=True)
class GaitRow:
    """One gait of the clock library.

    ``offsets``: per-leg phase offsets (FL, FR, RL, RR). ``cells``: feasible
    ``(f_lo, f_hi, s_lo, s_hi)`` boxes; a draw picks a cell uniformly, then
    (f, s) uniformly inside it. ``h_s``: lift-height range [m]. ``weight``: row
    draw weight. ``v_max``: the row is drawn only when |vx_cmd| <= v_max.
    """

    offsets: tuple[float, float, float, float]
    cells: tuple[tuple[float, float, float, float], ...]
    h_s: tuple[float, float]
    weight: float
    v_max: float = math.inf


GAIT_TABLE: dict[str, GaitRow] = {
    "trot": GaitRow((0.0, 0.5, 0.5, 0.0), ((2.5, 2.5, 0.65, 0.70),), (0.04, 0.06), 0.45),
    "bound": GaitRow((0.0, 0.0, 0.5, 0.5), ((2.5, 2.5, 0.65, 0.65),), (0.04, 0.06), 0.35),
    "gallop": GaitRow((0.6, 0.5, 0.0, 0.1), ((2.5, 2.5, 0.70, 0.75),), (0.04, 0.06), 0.20, v_max=5.0),
}
"""Library v2.1 (spec 3A, set by the pre-flight gate). Leg order FL, FR, RL, RR
(the ``wheels_ground_contact`` order). ``s`` is the swing FRACTION of the cycle;
planned swing for leg i iff ``frac(phase + offset_i) >= 1 - s``."""


class GaitClockCommand(CommandTerm):
    """Per-env gait clock for the TG teacher.

    Command ``[B, 10] = [sin, cos] x (FL, FR, RL, RR), s, f/4``; all zero while
    the clock is OFF (|commanded vx| < ``v_on``). Row, f, s, h_s are drawn at
    reset and at each upward crossing of ``v_on`` (the row set allowed by the
    twist's |vx| at that moment) and, in sample mode, whenever the clock is on and
    |vx| exceeds the current row's ``v_max``. The phase advances in place and keeps running
    while off. Every per-step write is in place: rollouts run under
    ``torch.inference_mode()``.
    """

    cfg: "GaitClockCommandCfg"

    def __init__(self, cfg: "GaitClockCommandCfg", env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.gait_names: tuple[str, ...] = tuple(sorted(cfg.gaits))
        rows = [cfg.gaits[g] for g in self.gait_names]
        dev = self.device
        self._offset_table = torch.tensor([r.offsets for r in rows], device=dev)
        self._weights = torch.tensor([r.weight for r in rows], device=dev)
        self._v_max = torch.tensor([r.v_max for r in rows], device=dev)
        self._h_lo = torch.tensor([r.h_s[0] for r in rows], device=dev)
        self._h_hi = torch.tensor([r.h_s[1] for r in rows], device=dev)
        n_cells = max(len(r.cells) for r in rows)
        cells = torch.zeros(len(rows), n_cells, 4, device=dev)
        self._n_cells = torch.tensor([len(r.cells) for r in rows], device=dev)
        for i, r in enumerate(rows):
            cells[i, : len(r.cells)] = torch.tensor(r.cells, device=dev)
        self._cells = cells
        z = lambda: torch.zeros(self.num_envs, device=dev)  # noqa: E731
        self.phase = z()
        self.freq = z()
        self.swing = z()
        self.h_s = z()
        self.time_on = z()
        self.row_idx = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
        self.offsets = torch.zeros(self.num_envs, 4, device=dev)
        self._was_on = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self._command = torch.zeros(self.num_envs, 10, device=dev)
        # Episode accumulators (ratio = sum / cnt, like twist's sprint_v_sum / sprint_cnt).
        self.metrics["phase_lock_sum"] = z()
        self.metrics["phase_lock_cnt"] = z()
        self.metrics["tg_clamp_frac_sum"] = z()
        self.metrics["tg_clamp_frac_cnt"] = z()
        # Sprint envs on the flat column: commanded and achieved body vx (the sprint lane widens
        # on the flat deficit, spec 6 / 7 v2.4; rough is capped at 4.5 m/s, so a flat + rough mean
        # cannot certify the top of the lane).
        self.metrics["sprint_flat_cmd_sum"] = z()
        self.metrics["sprint_flat_v_sum"] = z()
        self.metrics["sprint_flat_cnt"] = z()
        for g in self.gait_names:
            self.metrics[f"frac_{g}"] = z()

    def __str__(self) -> str:
        return (
            f"GaitClockCommand:\n"
            f"\tmode: {self.cfg.mode} (fixed={self.cfg.fixed})\n"
            f"\trows: {self.gait_names}\n"
            f"\tv_on: {self.cfg.v_on}"
        )

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _abs_vx(self) -> torch.Tensor:
        return self._env.command_manager.get_command(self.cfg.twist_name)[:, 0].abs()

    @property
    def on(self) -> torch.Tensor:
        """``[B]`` bool: clock active iff |commanded vx| >= ``v_on``."""
        return self._abs_vx() >= self.cfg.v_on

    def leg_phase(self) -> torch.Tensor:
        """``[B, 4]`` per-leg phase in [0, 1) from the internal phase."""
        return (self.phase[:, None] + self.offsets) % 1.0

    def planned_stance(self) -> torch.Tensor:
        """``[B, 4]`` bool: leg i planned in stance iff ``phi_i < 1 - s``."""
        return self.leg_phase() < (1.0 - self.swing)[:, None]

    def swing_progress(self) -> torch.Tensor:
        """``[B, 4]`` swing progress in [0, 1]; 0 while the leg is in planned stance."""
        s = self.swing[:, None]
        return ((self.leg_phase() - (1.0 - s)) / s).clamp(0.0, 1.0)

    def set_fixed(self, row: str, freq: float, swing: float, h_s: float) -> None:
        """Pin every env to one row / f / s / h_s (probe + student runs)."""
        if row not in self.cfg.gaits:
            raise KeyError(f"unknown gait {row!r}; have {self.gait_names}")
        self.cfg.mode = "fixed"
        self.cfg.fixed = (row, float(freq), float(swing), float(h_s))
        self._resample_command(torch.arange(self.num_envs, device=self.device))

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        dev = self.device
        if self.cfg.mode == "fixed":
            row, freq, swing, h_s = self.cfg.fixed
            idx = torch.full((n,), self.gait_names.index(row), dtype=torch.long, device=dev)
            self.freq[env_ids] = float(freq)
            self.swing[env_ids] = float(swing)
            self.h_s[env_ids] = float(h_s)
            self.phase[env_ids] = 0.0
        elif self.cfg.mode == "sample":
            allowed = self._abs_vx()[env_ids, None] <= self._v_max[None, :]
            idx = torch.multinomial(allowed.float() * self._weights[None, :], 1).squeeze(1)
            cell = (torch.rand(n, device=dev) * self._n_cells[idx]).long().clamp_max(self._n_cells[idx] - 1)
            box = self._cells[idx, cell]  # [n, 4] = f_lo, f_hi, s_lo, s_hi
            u = torch.rand(n, 3, device=dev)
            self.freq[env_ids] = box[:, 0] + u[:, 0] * (box[:, 1] - box[:, 0])
            self.swing[env_ids] = box[:, 2] + u[:, 1] * (box[:, 3] - box[:, 2])
            self.h_s[env_ids] = self._h_lo[idx] + u[:, 2] * (self._h_hi[idx] - self._h_lo[idx])
            self.phase[env_ids] = torch.rand(n, device=dev)
        else:
            raise ValueError(f"GaitClockCommandCfg.mode must be 'sample' or 'fixed', got {self.cfg.mode!r}")
        self.row_idx[env_ids] = idx
        self.offsets[env_ids] = self._offset_table[idx]
        self.time_on[env_ids] = 0.0
        self._was_on[env_ids] = self.on[env_ids]

    def _update_command(self) -> None:
        # In place: a tensor re-created under inference_mode could not be written
        # by the next reset / set_fixed outside it.
        self.phase.add_(self.freq * self._env.step_dt).remainder_(1.0)
        on = self.on
        crossed = (on & ~self._was_on).nonzero(as_tuple=True)[0]
        if len(crossed) > 0:
            self._resample_command(crossed)  # new draw, time_on = 0, phase per mode
        if self.cfg.mode == "sample":
            # A row is never run above its v_max: an env whose command rose past it without a
            # reset or an upward crossing of v_on (gallop 4.5 -> 5.5) is redrawn the same way.
            leak = (on & (self._abs_vx() > self._v_max[self.row_idx])).nonzero(as_tuple=True)[0]
            if len(leak) > 0:
                self._resample_command(leak)
                crossed = torch.cat((crossed, leak))
        self.time_on.add_(on.float() * self._env.step_dt)
        self.time_on[crossed] = 0.0
        self._was_on.copy_(on)
        ang = 2.0 * math.pi * self.leg_phase()
        self._command[:, 0:8:2] = torch.sin(ang)
        self._command[:, 1:8:2] = torch.cos(ang)
        self._command[:, 8] = self.swing
        self._command[:, 9] = self.freq / 4.0
        self._command[~on] = 0.0

    def lock_now(self) -> torch.Tensor:
        """``[B]``: fraction of the four legs whose contact (> ``contact_threshold``)
        matches the planned stance at this step (independent of ``on``)."""
        contact = self._env.scene[self.cfg.contact_sensor_name]
        force = contact.data.force
        assert force is not None
        in_stance = force.norm(dim=-1) > self.cfg.contact_threshold
        return (in_stance == self.planned_stance()).float().mean(dim=1)

    def add_clamp_count(self, n_clamped: torch.Tensor, n_stance: torch.Tensor) -> None:
        """Called by the TG action term: per-env count of clamped joint targets and of
        planned-stance joint targets this step; ratio = sum / cnt over the episode."""
        self.metrics["tg_clamp_frac_sum"] += n_clamped
        self.metrics["tg_clamp_frac_cnt"] += n_stance

    def _flat_column(self) -> torch.Tensor | None:
        """``[B]`` bool: env spawned on the ``cfg.flat_terrain`` column (curriculum mode only:
        random tiles carry no column meaning, so None there and when the scene has no generator)."""
        terrain = getattr(self._env.scene, "terrain", None)
        gen = getattr(getattr(getattr(getattr(self._env, "cfg", None), "scene", None), "terrain", None),
                      "terrain_generator", None)
        if terrain is None or gen is None or not gen.curriculum:
            return None
        cols = list(gen.sub_terrains.keys())
        if self.cfg.flat_terrain not in cols:
            return None
        return terrain.terrain_types.long() == cols.index(self.cfg.flat_terrain)

    def _update_sprint_flat(self) -> None:
        try:
            twist = self._env.command_manager.get_term(self.cfg.twist_name)
        except KeyError:
            return
        is_sprint = getattr(twist, "is_sprint_env", None)
        if is_sprint is None:
            return
        flat = self._flat_column()
        if flat is None:
            return
        # Course (target caps): the FLAT TILE UNDER the robot, not the spawn column -- a
        # flat-spawned sprinter crosses stair / block tiles, where it is asked to slow down.
        caps_now = getattr(twist, "_target_caps_now", None)
        tiles = twist.current_tiles() if caps_now is not None and caps_now() is not None else None
        if tiles is not None:
            cols = list(self._env.cfg.scene.terrain.terrain_generator.sub_terrains.keys())
            flat = tiles[1] == cols.index(self.cfg.flat_terrain)
        mask = is_sprint & flat
        # Skip the acceleration after each command change (twist resample or
        # reset): a tracker that holds every command still lags while it speeds
        # up, and pooling those steps read a perfect steady-state tracker as
        # 0.3 m/s behind at 5.5-6 m/s (final-review re-review).
        since = getattr(twist, "time_since_resample", None)
        if since is not None:
            mask = mask & (since >= self.cfg.sprint_settle_s)
        m = mask.float()
        cmd_vx = self._env.command_manager.get_command(self.cfg.twist_name)[:, 0]
        v_b = twist.robot.data.root_link_lin_vel_b[:, 0]
        self.metrics["sprint_flat_cmd_sum"] += cmd_vx * m
        self.metrics["sprint_flat_v_sum"] += v_b * m
        self.metrics["sprint_flat_cnt"] += m

    def _update_metrics(self) -> None:
        on = self.on.float()
        self.metrics["phase_lock_sum"] += self.lock_now() * on
        self.metrics["phase_lock_cnt"] += on
        self._update_sprint_flat()
        for i, g in enumerate(self.gait_names):
            self.metrics[f"frac_{g}"].copy_((self.row_idx == i).float())  # in place, see _update_command


@dataclass(kw_only=True)
class GaitClockCommandCfg(CommandTermCfg):
    """Config for :class:`GaitClockCommand`."""

    gaits: dict[str, GaitRow] = field(default_factory=lambda: dict(GAIT_TABLE))
    mode: str = "sample"
    """``"sample"``: draw row / f / s / h_s / phase from the table. ``"fixed"``: every
    env runs :attr:`fixed` with phase pinned to 0 at reset and at each crossing."""
    fixed: tuple[str, float, float, float] = ("bound", 2.5, 0.65, 0.05)
    """``(row, freq_hz, swing_fraction, h_s_m)`` used in fixed mode."""
    v_on: float = 3.5
    """Clock on iff |commanded vx| >= this (m/s); below it the command is zero."""
    twist_name: str = "twist"
    contact_sensor_name: str = "wheels_ground_contact"
    contact_threshold: float = 10.0
    """Contact force [N] above which a wheel counts as in stance for ``phase_lock``."""
    flat_terrain: str = "flat"
    """Sub-terrain whose sprint envs feed ``sprint_flat_{cmd,v}_sum`` / ``sprint_flat_cnt``."""
    sprint_settle_s: float = 1.5
    """Seconds after a twist resample (or reset) before a flat sprint step counts
    towards the tracking accumulators (excludes the acceleration transient)."""
    resampling_time_range: tuple[float, float] = (1e9, 1e9)

    def build(self, env: ManagerBasedRlEnv) -> GaitClockCommand:
        return GaitClockCommand(self, env)


def cap_xy_norm(cmd: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
    """``cmd`` [N, 3] with its xy part scaled down so ``||xy|| <= cap`` [N] (inf = no cap);
    direction and yaw kept. Returns a new tensor."""
    mag = torch.linalg.norm(cmd[:, :2], dim=1)
    scale = torch.where(mag > cap, cap / mag.clamp_min(1e-6), torch.ones_like(mag))
    out = cmd.clone()
    out[:, :2] = cmd[:, :2] * scale.unsqueeze(1)
    return out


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
        self.tile_exam.add_steps(tiles[0], tiles[1], capped & (self.time_since_resample >= settle),
                                 v_par, cap)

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
        names = tuple(getattr(self.cfg, "dash_terrains", ("flat",)) or ())
        draw = (resetting & (torch.rand(env_ids.numel(), device=self.device) <= frac)
                & self._sprint_terrain_mask(env_ids, names))
        self.is_dash_env[env_ids] = hold | draw
        new = env_ids[draw]
        if new.numel() > 0:
            lo, hi = (float(v) for v in self.cfg.dash_range)
            self._dash_cmd[new] = 0.0
            self._dash_cmd[new, 0] = lo + torch.rand(new.numel(), device=self.device) * (hi - lo)
            self.dash_time[new] = 0.0
        ids = env_ids[hold | draw]
        if ids.numel() == 0:
            return
        self.vel_command_b[ids] = self._dash_cmd[ids]
        self.vel_command_w[ids] = self._dash_cmd[ids]
        self.is_sprint_env[ids] = True
        self.is_standing_env[ids] = False
        self.is_heading_env[ids] = False
        self.is_world_env[ids] = False

    def _resample_lanes(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        self.time_since_resample[env_ids] = 0.0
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
        sprint_now = self.is_sprint_env & ~capped
        self.metrics["sprint_v_sum"] += torch.where(sprint_now, v_xy[:, 0], zero)
        self.metrics["sprint_cnt"] += sprint_now.float()
        # DASH lane: mean forward speed over the first ``dash_window_s`` of the episode, from
        # the standing start (the evaluator's 100 m dash; 18 s at 5.1 m/s is ~92 m).
        self.dash_time += dt
        win = float(getattr(self.cfg, "dash_window_s", 18.0))
        in_win = self.is_dash_env & (self.dash_time <= win)
        self.metrics["dash_v_sum"] += torch.where(in_win, v_xy[:, 0], zero)
        self.metrics["dash_cnt"] += in_win.float()
        # Per-axis band accumulation. The 0.5 floor keeps the band away from
        # near-zero commands, where a relative error is meaningless. Probe envs
        # are excluded everywhere: they are commanded beyond their cap, so
        # scoring them would keep the gate shut.
        cap_x, cap_y, cap_yaw = self._axis_caps()
        self.time_since_resample += dt
        settle = float(getattr(self.cfg, "band_settle_s", 0.0))
        certifies = (~self.is_probe_env & ~self.is_sprint_env & ~capped
                     & (self.time_since_resample >= settle))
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
    """Forward command range [m/s] of the dash lane."""
    dash_terrains: tuple[str, ...] = ("flat",)
    """Sub-terrain names whose envs may be dash envs (curriculum mode)."""
    dash_window_s: float = 18.0
    """Seconds after the reset over which ``dash_v_sum`` / ``dash_cnt`` accumulate."""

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
