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
        # SPRINT lane: straight-ahead commands above the cap, never certified.
        # Achieved forward speed summed over sprint steps (TensorBoard mean =
        # sprint_v_sum / sprint_cnt; mjlab logs a metric's episode-end value).
        self.is_sprint_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.metrics["sprint_v_sum"] = z()
        self.metrics["sprint_cnt"] = z()
        # Sprint envs whose forward command follows their own speed
        # (``sprint_acs_frac``, adaptive command scheduling).
        self.is_acs_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.probe_axis = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        # Seconds since this env's twist command was last resampled. The band
        # accumulators skip the first ``band_settle_s`` of every segment, so the
        # speed gate scores steady-state tracking, not the catch-up transient.
        self.time_since_resample = torch.zeros(self.num_envs, device=self.device)
        # Rise timing (``rise_min_gap``): a new segment is opened one step after
        # its resample, when the speed it starts from is in the sim state.
        self._rise_new = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._rise_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._rise_gap0 = z()
        self._rise_t = z()
        for _k in ("rise_gap", "rise_time", "rise_seg", "rise_cnt"):
            self.metrics[_k] = z()
        # Terrain-cap band (``terrain_cap_metrics``): steps whose ||cmd_xy|| is
        # near the env's own terrain-column cap, read by
        # mdp.curriculums.terrain_speed_caps_from_tracking.
        if getattr(cfg, "terrain_cap_metrics", False):
            for _k in ("tcap_err", "tcap_mag", "tcap_cnt"):
                self.metrics[_k] = z()
        # Terrain row each env's current episode runs on, set at its command
        # reset (after the terrain curriculum has moved it). The per-row-band
        # cap curriculum reads it for the episode that just ended, since by then
        # ``terrain_levels`` already holds the next episode's row.
        self.episode_terrain_level = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # Over-ask (``terrain_cap_overask_frac``): ||cmd_xy|| the actor is shown
        # for envs whose command the terrain cap cut; 0 = shown as commanded.
        self.overask_norm = torch.zeros(self.num_envs, device=self.device)
        # Condition headroom (``headroom_*_mps``): per-episode sums over settled
        # steps of headroom envs whose command sits near their lowered ceiling.
        # ``*_short`` is the one-sided shortfall max(0, cmd_x - v_x).
        if self._headroom_on():
            for _k in ("hroom_err", "hroom_short", "hroom_mag", "hroom_cnt", "hroom_cut",
                       "hroom_pay_short", "hroom_pay_cnt", "hroom_row_short", "hroom_row_cnt"):
                self.metrics[_k] = z()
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
        cap_y = self._lateral_caps()
        return (
            one * float(rng.lin_vel_x[1]),
            one * float(rng.lin_vel_y[1]) if cap_y is None else cap_y,
            one * float(rng.ang_vel_z[1]),
        )

    def _lateral_caps(self) -> torch.Tensor | None:
        """``[num_envs]`` lateral ceiling from ``lateral_cap_by_row``, or None."""
        by_row = getattr(self.cfg, "lateral_cap_by_row", None)
        if by_row is None:
            return None
        lo, hi = (float(v) for v in by_row)
        terrain = getattr(self._env.scene, "terrain", None)
        gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
        levels = getattr(terrain, "terrain_levels", None) if terrain is not None else None
        if levels is None or gen is None or not gen.curriculum:
            return torch.full((self.num_envs,), hi, device=self.device)
        span = max(int(terrain.terrain_origins.shape[0]) - 1, 1)
        d = (levels.float() / span).clamp(0.0, 1.0).to(self.device)
        return lo + (hi - lo) * d

    def _rescale_lateral(self, env_ids: torch.Tensor) -> None:
        """Map the uniform ``ranges.lin_vel_y`` sample onto each env's ceiling."""
        cap_y = self._lateral_caps()
        if cap_y is None:
            return
        full = float(self.cfg.ranges.lin_vel_y[1])
        s = cap_y[env_ids] / max(full, 1e-6)
        self.vel_command_b[env_ids, 1] *= s
        self.vel_command_w[env_ids, 1] *= s

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self._resample_lanes(env_ids)
        self._apply_terrain_speed_caps(env_ids)
        self._apply_headroom(env_ids, world_too=True)
        self._apply_lat_acc_limit(env_ids)

    def _headroom_on(self) -> bool:
        return float(getattr(self.cfg, "headroom_payload_mps", 0.0)) > 0.0 or float(
            getattr(self.cfg, "headroom_row_mps", 0.0)
        ) > 0.0

    def _headroom(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """For ``env_ids``: (forward ceiling [m/s], env gets headroom, payload
        [kg], row difficulty). Payload is 0 without a payload term."""
        from .domain_randomization import (  # noqa: PLC0415
            payload_kg,
            speed_exam_env_mask,
            terrain_column_mask,
            terrain_difficulty,
        )

        cfg = self.cfg
        cap = self._axis_caps()[0][env_ids]
        kg_all = payload_kg(self._env, cfg.headroom_payload_event)
        kg = kg_all[env_ids] if kg_all is not None else torch.zeros_like(cap)
        d = terrain_difficulty(self._env, env_ids)
        cut = float(cfg.headroom_payload_mps) * kg / float(cfg.headroom_payload_ref_kg) + float(cfg.headroom_row_mps) * d
        ceil = (cap - cut).clamp_min(0.0)
        on = terrain_column_mask(self._env, env_ids, tuple(cfg.headroom_terrains))
        on &= ~speed_exam_env_mask(self._env, env_ids)
        on &= ~self.is_sprint_env[env_ids] & ~self.is_probe_env[env_ids]
        return ceil, on, kg, d

    def _apply_headroom(self, env_ids: torch.Tensor | slice, world_too: bool) -> None:
        """Scale ``cmd_xy`` so the forward command stays under the env's
        condition ceiling (forward commands only). ``world_too`` also scales the
        world-frame command (resample); per step only the body command is
        clipped, since twist rebuilds it from the world frame every step."""
        if not self._headroom_on():
            return
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        if env_ids.numel() == 0:
            return
        ceil, on, _, _ = self._headroom(env_ids)
        vx = self.vel_command_b[env_ids, 0]
        over = on & (vx > ceil)
        scale = torch.where(over, ceil / vx.clamp_min(1e-6), torch.ones_like(vx))
        self.vel_command_b[env_ids, :2] *= scale.unsqueeze(1)
        if world_too:
            self.vel_command_w[env_ids, :2] *= scale.unsqueeze(1)

    def _apply_lat_acc_limit(self, env_ids: torch.Tensor | slice) -> None:
        """|wz| <= max_lat_acc / |vx|: a turn at speed v and rate wz needs a
        sideways acceleration v * wz, which the wheels must hold by friction and
        the stance must hold against rollover. Only commands the robot can
        physically follow are sampled (Margolis et al., RSS 2022)."""
        a = getattr(self.cfg, "max_lat_acc", None)
        if a is None:
            return
        vx = self.vel_command_b[env_ids, 0].abs().clamp_min(1e-3)
        lim = float(a) / vx
        wz = torch.maximum(torch.minimum(self.vel_command_b[env_ids, 2], lim), -lim)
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

    def _band_cap_table(self) -> torch.Tensor | None:
        """``[cols, bands]`` per-row-band ``||cmd_xy||`` cap (inf = none) from
        ``terrain_band_speed_caps``, or None when unused. Resolved lazily and
        cached in ``_band_table``, like :meth:`_terrain_cap_table`."""
        caps = getattr(self.cfg, "terrain_band_speed_caps", None) or {}
        if not caps:
            return None
        if getattr(self, "_band_table", None) is not None:
            return self._band_table
        terrain = getattr(self._env.scene, "terrain", None)
        gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
        if terrain is None or gen is None or not gen.curriculum:
            return None
        names = list(gen.sub_terrains.keys())
        n_bands = len(self.cfg.terrain_cap_row_edges) + 1
        table = torch.full((len(names), n_bands), float("inf"), device=self.device)
        for name, band_caps in caps.items():
            if name not in names:
                raise ValueError(f"terrain band caps name {name!r} not in sub_terrains {names}")
            if len(band_caps) != n_bands:
                raise ValueError(f"terrain band caps {name!r}: {len(band_caps)} caps for {n_bands} bands")
            table[names.index(name)] = torch.tensor([float(c) for c in band_caps], device=self.device)
        self._band_table = table
        return table

    def terrain_band(self, levels: torch.Tensor) -> torch.Tensor:
        """Row band index of terrain rows ``levels``: the number of
        ``terrain_cap_row_edges`` at or below each row."""
        edges = torch.as_tensor(tuple(self.cfg.terrain_cap_row_edges), device=levels.device, dtype=torch.long)
        if edges.numel() == 0:
            return torch.zeros_like(levels, dtype=torch.long)
        return torch.bucketize(levels.long(), edges, right=True)

    def terrain_speed_cap(self, env_ids: torch.Tensor | None = None) -> torch.Tensor | None:
        """``[M]`` ``||cmd_xy||`` cap of each env's terrain cell (inf = none):
        the lower of its column's ``terrain_speed_caps`` entry and its row
        band's ``terrain_band_speed_caps`` entry. None when neither is in use
        (no caps, or not in curriculum mode). All envs when ``env_ids`` is None."""
        table = self._terrain_cap_table()
        band = self._band_cap_table()
        if table is None and band is None:
            return None
        terrain = self._env.scene.terrain
        ids = slice(None) if env_ids is None else env_ids
        cols = terrain.terrain_types[ids].long()
        cap = table[cols, 0] if table is not None else torch.full(cols.shape, float("inf"), device=self.device)
        if band is not None:
            cap = torch.minimum(cap, band[cols, self.terrain_band(terrain.terrain_levels[ids])])
        return cap

    @property
    def observed_command(self) -> torch.Tensor:
        """``[num_envs, 3]`` the command as the actor sees it: :attr:`command`,
        except that envs over-asked at their last resample
        (``terrain_cap_overask_frac``) see ``cmd_xy`` stretched back to the
        norm it had before the terrain cap cut it (at most the fleet's forward
        cap ``ranges.lin_vel_x[1]``), in the capped command's direction.
        Rewards, metrics and the critic score :attr:`command`."""
        cmd = self.vel_command_b
        if float(getattr(self.cfg, "terrain_cap_overask_frac", 0.0)) <= 0.0:
            return cmd
        xy = cmd[:, :2]
        n = torch.linalg.norm(xy, dim=1)
        want = self.overask_norm.clamp(max=float(self.cfg.ranges.lin_vel_x[1]))
        k = torch.where((want > n) & (n > 1e-3), want / n.clamp_min(1e-3), torch.ones_like(n))
        return torch.cat((xy * k.unsqueeze(1), cmd[:, 2:]), dim=1)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict[str, float]:
        extras = super().reset(env_ids)
        levels = getattr(getattr(self._env.scene, "terrain", None), "terrain_levels", None)
        if levels is not None:
            ids = slice(None) if env_ids is None else env_ids
            self.episode_terrain_level[ids] = levels[ids].long()
        return extras

    def _apply_terrain_speed_caps(self, env_ids: torch.Tensor) -> None:
        """Scale ``cmd_xy`` down to the env's terrain cap (column, and row band
        with ``terrain_band_speed_caps``); the column's yaw cap clips ``wz``.

        A 4 m/s command into an 11 cm staircase can never meet the terrain
        promotion's 90%-of-commanded-displacement bar, so without this the
        stairs column would hold its envs at level 0 forever.
        """
        cap = self.terrain_speed_cap(env_ids) if env_ids.numel() > 0 else None
        if cap is None:
            return
        table = self._terrain_cap_table()
        if table is not None:
            ycap = table[self._env.scene.terrain.terrain_types[env_ids].long(), 1]
            wz = self.vel_command_b[env_ids, 2]
            self.vel_command_b[env_ids, 2] = torch.clamp(wz, -ycap, ycap)
            self.vel_command_w[env_ids, 2] = self.vel_command_b[env_ids, 2]
        xy = self.vel_command_b[env_ids, :2]
        mag = torch.linalg.norm(xy, dim=1)
        scale = torch.where(mag > cap, cap / mag.clamp_min(1e-6), torch.ones_like(mag))
        self.vel_command_b[env_ids, :2] = xy * scale.unsqueeze(1)
        frac = float(getattr(self.cfg, "terrain_cap_overask_frac", 0.0))
        if frac > 0.0:
            ask = (scale < 1.0) & (torch.rand(mag.shape, device=self.device) < frac)
            shown = mag
            margin = getattr(self.cfg, "terrain_cap_overask_margin", None)
            if margin is not None:
                shown = torch.minimum(mag, cap + float(margin))
            self.overask_norm[env_ids] = torch.where(ask, shown, torch.zeros_like(mag))
        # World-frame envs rebuild the body command from vel_command_w every
        # step; a rotation keeps the norm, so the same factor applies.
        self.vel_command_w[env_ids, :2] *= scale.unsqueeze(1)

    def _update_command(self) -> None:
        super()._update_command()
        # Heading envs rewrite the yaw command every step (clipped to the cfg
        # range only), so the yaw limits must be re-applied here.
        self._apply_lat_acc_limit(slice(None))
        # World-frame envs get their body command rebuilt above, and a continued
        # episode may carry a command up to its previous one: clip every step.
        self._apply_headroom(slice(None), world_too=False)
        table = self._terrain_cap_table()
        if table is None:
            return
        ycap = table[self._env.scene.terrain.terrain_types.long(), 1]
        if torch.isfinite(ycap).any():
            self.vel_command_b[:, 2] = torch.clamp(self.vel_command_b[:, 2], -ycap, ycap)

    def _sprint_terrain_mask(self, env_ids: torch.Tensor) -> torch.Tensor:
        """``[len(env_ids)]`` bool: env spawned on one of ``cfg.sprint_terrains``.
        All-true when no names are given or outside curriculum mode (play/eval:
        random tiles, no column meaning)."""
        names = tuple(getattr(self.cfg, "sprint_terrains", ()) or ())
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

    def _sprint_acs(self, ids: torch.Tensor, hi: torch.Tensor) -> None:
        """Adaptive command scheduling (Tao et al. 2026, arXiv 2609.13289) on a
        ``sprint_acs_frac`` share of the sprint envs ``ids``: the forward command
        is the env's current forward speed plus ``U[-acs_delta, +acs_delta]``,
        clipped to ``[0, hi]`` (``hi``: the sprint lane's top for each env), and
        the env resamples after ``acs_resample_s`` instead of the cfg's time.

        A fresh episode (``command_counter`` 0: the reset resample) counts as
        standing, so the env climbs from rest. Stepping the command by at most
        ``acs_delta`` from the speed the robot holds keeps it near what it can
        reach: the paper's uniform-sampling ablation chased unreachable commands
        and pitched forward (11.0 vs 12.4 m/s, 45 % more pitch/roll rate)."""
        frac = float(getattr(self.cfg, "sprint_acs_frac", 0.0))
        if frac <= 0.0 or ids.numel() == 0:
            return
        sel = torch.rand(ids.numel(), device=self.device) < frac
        acs = ids[sel]
        if acs.numel() == 0:
            return
        hi = hi[sel]
        v = self.robot.data.root_link_lin_vel_b[acs, 0]
        v = torch.where(self.command_counter[acs] == 0, torch.zeros_like(v), v)
        d = float(self.cfg.acs_delta)
        cmd = v + (2.0 * torch.rand(acs.numel(), device=self.device) - 1.0) * d
        self.vel_command_b[acs, 0] = torch.minimum(cmd.clamp_min(0.0), hi)
        t = getattr(self.cfg, "acs_resample_s", None)
        if t is not None:
            self.time_left[acs] = float(t)
        self.is_acs_env[acs] = True

    def _resample_lanes(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        self._rescale_lateral(env_ids)
        self.time_since_resample[env_ids] = 0.0
        self._rise_new[env_ids] = True
        self._rise_active[env_ids] = False
        if env_ids.numel() == 0:
            return
        caps = self._axis_caps()
        n = env_ids.numel()

        # ---- sprint lane ----
        # A fixed share of envs on the sprint terrains is commanded STRAIGHT
        # AHEAD at a speed drawn from ``sprint_range``, independent of the speed
        # cap. The speed exam cannot raise the cap past what rolling tracks, so
        # without this lane the policy never sees 4-6 m/s commands and has no
        # reason to find leg propulsion. Sprint envs never certify.
        self.is_sprint_env[env_ids] = False
        self.is_acs_env[env_ids] = False
        sp_frac = float(getattr(self.cfg, "rel_sprint_envs", 0.0))
        if sp_frac > 0.0:
            sel = torch.rand(n, device=self.device) <= sp_frac
            sel &= ~self.is_standing_env[env_ids] & ~self.is_heading_env[env_ids]
            sel &= self._sprint_terrain_mask(env_ids)
            ids = env_ids[sel]
            if ids.numel() > 0:
                m = ids.numel()
                lo, hi = (float(v) for v in self.cfg.sprint_range)
                hi = torch.full((m,), hi, device=self.device)
                margin = getattr(self.cfg, "sprint_cap_margin", None)
                if margin is not None:
                    # Top of the range follows the cap: never below lo.
                    hi = torch.clamp(caps[0][ids] + float(margin), min=lo).minimum(hi)
                self.vel_command_b[ids, 0] = lo + torch.rand(m, device=self.device) * (hi - lo)
                self._sprint_acs(ids, hi)
                # Straight ahead, except a ``sprint_turn_frac`` share that keeps
                # its sampled lateral and yaw commands (the lat-acc limit runs
                # after the lanes, so the turn stays feasible at speed).
                straight = torch.rand(m, device=self.device) >= float(getattr(self.cfg, "sprint_turn_frac", 0.0))
                # Turning sprints: |wz| at least ``sprint_turn_min_frac`` of the
                # yaw cap, random sign (0 = keep the sampled yaw, which is
                # mostly a small turn); the lat-acc limit still clips it.
                tmin = float(getattr(self.cfg, "sprint_turn_min_frac", 0.0))
                if tmin > 0.0:
                    wcap = caps[2][ids]
                    mag = wcap * (tmin + torch.rand(m, device=self.device) * (1.0 - tmin))
                    sign = torch.where(torch.rand(m, device=self.device) < 0.5, -1.0, 1.0)
                    self.vel_command_b[ids, 2] = torch.where(straight, self.vel_command_b[ids, 2], sign * mag)
                self.vel_command_b[ids, 1] = torch.where(straight, 0.0, self.vel_command_b[ids, 1])
                self.vel_command_b[ids, 2] = torch.where(straight, 0.0, self.vel_command_b[ids, 2])
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_sprint_env[ids] = True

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
            sel &= ~self.is_forward_env[env_ids]  # forward-only envs keep y = yaw = 0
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
        self.metrics["sprint_v_sum"] += torch.where(self.is_sprint_env, v_xy[:, 0], zero)
        self.metrics["sprint_cnt"] += self.is_sprint_env.float()
        # Per-axis band accumulation. The 0.5 floor keeps the band away from
        # near-zero commands, where a relative error is meaningless. Probe envs
        # are excluded everywhere: they are commanded beyond their cap, so
        # scoring them would keep the gate shut.
        cap_x, cap_y, cap_yaw = self._axis_caps()
        self.time_since_resample += dt
        settle = float(getattr(self.cfg, "band_settle_s", 0.0))
        certifies = ~self.is_probe_env & ~self.is_sprint_env & (self.time_since_resample >= settle)
        push_skip = getattr(self.cfg, "band_push_skip_s", None)
        if push_skip is not None:
            from .domain_randomization import time_since_push  # noqa: PLC0415

            t_push = time_since_push(self._env)
            if t_push is not None:
                certifies = certifies & (t_push > float(push_skip))
        if getattr(self.cfg, "rise_min_gap", None) is not None:
            self._update_rise(self.vel_command_b[:, 0], v_xy[:, 0], cap_x, dt)
        if "tcap_cnt" in self.metrics:
            tcap = self.terrain_speed_cap()
            if tcap is not None:
                cmd_n = torch.norm(cmd_xy, dim=1)
                band = torch.isfinite(tcap) & certifies & (
                    cmd_n > float(self.cfg.terrain_cap_band_frac) * torch.nan_to_num(tcap, posinf=0.0)
                )
                self.metrics["tcap_err"] += torch.where(band, err, zero)
                self.metrics["tcap_mag"] += torch.where(band, cmd_n, zero)
                self.metrics["tcap_cnt"] += band.float()
        if "hroom_cnt" in self.metrics:
            all_ids = torch.arange(self.num_envs, device=self.device)
            ceil, on, kg, d = self._headroom(all_ids)
            cmd_x = self.vel_command_b[:, 0]
            cut = (cap_x - ceil).clamp_min(0.0)
            band = on & certifies & (cut > 0.0) & (cmd_x > float(self.cfg.terrain_cap_band_frac) * ceil)
            short = (cmd_x - v_xy[:, 0]).clamp_min(0.0)
            ex = (cmd_x - v_xy[:, 0]).abs()
            heavy = band & (kg >= float(self.cfg.headroom_heavy_kg))
            hard = band & (d >= float(self.cfg.headroom_hard_row))
            for k, sel, val in (
                ("hroom_err", band, ex), ("hroom_short", band, short), ("hroom_mag", band, cmd_x),
                ("hroom_cnt", band, torch.ones_like(ex)), ("hroom_cut", band, cut),
                ("hroom_pay_short", heavy, short), ("hroom_pay_cnt", heavy, torch.ones_like(ex)),
                ("hroom_row_short", hard, short), ("hroom_row_cnt", hard, torch.ones_like(ex)),
            ):
                self.metrics[k] += torch.where(sel, val, zero)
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

    def _update_rise(self, cmd_x: torch.Tensor, v_x: torch.Tensor, cap_x: torch.Tensor, dt: float) -> None:
        """Rise timing per command segment (see ``rise_min_gap``). Per episode,
        ``rise_seg`` counts timed segments, ``rise_cnt`` those that reached the
        command, ``rise_gap`` / ``rise_time`` sum their starting gap [m/s] and
        time to reach [s]; the exam's mean acceleration is the ratio of sums."""
        gap = (cmd_x - v_x).abs()
        mag = cmd_x.abs()
        thr = torch.minimum(torch.clamp(0.75 * cap_x, min=0.5), 0.9 * cap_x)
        # torch.where throughout, no .any(): no host sync on the step path.
        new = self._rise_new
        open_ = new & (mag > thr) & (gap >= float(self.cfg.rise_min_gap)) & ~self.is_probe_env & ~self.is_sprint_env
        self._rise_active = torch.where(new, open_, self._rise_active)
        self._rise_gap0 = torch.where(open_, gap, self._rise_gap0)
        self._rise_t = torch.where(open_, torch.zeros_like(gap), self._rise_t)
        self.metrics["rise_seg"] += open_.float()
        self._rise_new = torch.zeros_like(new)
        act = self._rise_active
        self._rise_t = torch.where(act, self._rise_t + dt, self._rise_t)
        tol = torch.clamp(float(self.cfg.rise_tol_frac) * mag, min=float(self.cfg.rise_tol_abs))
        done = act & (gap <= tol)
        self.metrics["rise_gap"] += torch.where(done, self._rise_gap0, torch.zeros_like(gap))
        self.metrics["rise_time"] += torch.where(done, self._rise_t, torch.zeros_like(gap))
        self.metrics["rise_cnt"] += done.float()
        self._rise_active = act & ~done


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
    band_push_skip_s: float | None = None
    """Seconds after a ``push_force`` push ends (and while it acts) that the
    band/lo accumulators ignore, so the speed exam does not score the push
    response (pushes are random in heading, forward ones included). None
    (default) = pushes are scored."""
    rise_min_gap: float | None = None
    """Rise metrics (``rise_gap`` / ``rise_time`` / ``rise_seg`` / ``rise_cnt``,
    read by the speed exam): a segment whose forward command is in the high
    band and is at least this far [m/s] from the speed one step after the
    resample is timed until ``|cmd_x - v_x| <= max(rise_tol_frac |cmd_x|,
    rise_tol_abs)``. Probe and sprint envs are not timed. None (default) = off."""
    rise_tol_frac: float = 0.1
    rise_tol_abs: float = 0.2

    rel_axis_only_envs: float = 0.0
    """Fraction of non-standing, non-heading envs given a PURE lateral or PURE
    yaw command each resample (50/50), magnitude uniform on
    ``[axis_only_min_frac * cap, cap]`` with random sign. 0.0 disables."""
    rel_sprint_envs: float = 0.0
    """Fraction of eligible envs (non-standing, non-heading, spawned on
    ``sprint_terrains``) commanded straight ahead at a speed uniform on
    ``sprint_range``, INDEPENDENT of the speed cap. They train normally but
    never certify (like probe envs). 0.0 disables the lane."""
    sprint_range: tuple[float, float] = (3.5, 6.0)
    """Forward command range [m/s] of the sprint lane."""
    sprint_turn_frac: float = 0.0
    """Share of sprint envs that keep their sampled lateral and yaw commands
    (clipped by ``max_lat_acc``) instead of running straight ahead."""
    sprint_turn_min_frac: float = 0.0
    """Turning sprint envs draw ``|wz|`` uniform on ``[f, 1] x`` the yaw cap
    with a random sign (before ``max_lat_acc``). 0 (default) = keep the sampled
    yaw command."""
    sprint_cap_margin: float | None = None
    """If set, the sprint range's top is ``min(cap_x + margin, sprint_range[1])``
    (never below ``sprint_range[0]``), so sprint commands follow the speed cap.
    None (default) = the fixed ``sprint_range``."""
    sprint_terrains: tuple[str, ...] = ("flat",)
    """Sub-terrain names whose envs may be sprint envs (curriculum mode)."""
    sprint_acs_frac: float = 0.0
    """Share of sprint envs whose forward command follows their own speed
    (adaptive command scheduling): ``vx + U[-acs_delta, acs_delta]``, clipped to
    ``[0, top of the sprint range]``. 0.0 (default) disables."""
    acs_delta: float = 1.0
    """ACS command step around the current forward speed [m/s]."""
    acs_resample_s: float | None = None
    """Resampling time [s] of ACS envs; None = the cfg's ``resampling_time_range``."""
    axis_only_min_frac: float = 0.4
    terrain_speed_caps: dict[str, float] = field(default_factory=dict)
    """``{sub_terrain name: max ||cmd_xy||}``, applied after every lane in
    curriculum mode. Empty (default) caps nothing."""
    terrain_yaw_caps: dict[str, float] = field(default_factory=dict)
    """``{sub_terrain name: max |wz|}`` [rad/s], same mechanism."""
    lateral_cap_by_row: tuple[float, float] | None = None
    """``(cap on row 0, cap on the last row)`` [m/s]: each env's lateral command
    ceiling grows linearly with its terrain row (curriculum mode; elsewhere the
    last-row cap). The sampled ``lin_vel_y`` is rescaled from
    ``ranges.lin_vel_y`` to the env's ceiling, which the axis-only and probe
    lanes use as their lateral cap. ``ranges.lin_vel_y`` must be
    ``(-cap on the last row, +cap on the last row)``. None (default) = the
    fleet-wide ``ranges.lin_vel_y``."""
    terrain_cap_row_edges: tuple[int, ...] = ()
    """Terrain rows at which a new speed-cap band starts, ascending: ``(5, 10,
    15)`` makes bands of rows 0-4, 5-9, 10-14 and 15+. Empty (default) = one
    band. Used by ``terrain_band_speed_caps``."""
    terrain_band_speed_caps: dict[str, tuple[float, ...]] = field(default_factory=dict)
    """``{sub_terrain name: (cap of band 0, band 1, ...)}`` max ``||cmd_xy||``
    per row band of ``terrain_cap_row_edges`` (curriculum mode), applied with
    ``terrain_speed_caps`` (the lower of the two wins). Empty (default) caps
    nothing."""
    terrain_cap_overask_frac: float = 0.0
    """Share of the resamples cut by a terrain cap whose command the actor
    still sees at its uncut ``||cmd_xy||`` (:attr:`XTerraVelocityCommand.observed_command`,
    read by :func:`observations.generated_commands`), while rewards,
    metrics and the critic score the capped command: asked for more than the
    ground allows, as an operator commanding top speed everywhere would, the
    policy is paid for the speed the terrain allows. 0 (default) = off."""
    terrain_cap_overask_margin: float | None = None
    """If set, an over-asked env is shown at most its terrain cap plus this
    [m/s] (and never more than its uncut command or the fleet cap). None
    (default) = shown the uncut command."""
    max_lat_acc: float | None = None
    """Max sideways acceleration |vx * wz| [m/s^2] of a sampled command: the
    yaw command is clipped to ``max_lat_acc / |vx|`` at every resample and
    step. None (default) = off."""
    terrain_cap_metrics: bool = False
    """Accumulate ``tcap_err`` / ``tcap_mag`` / ``tcap_cnt`` per episode: steps
    on a column with a finite ``terrain_speed_caps`` entry whose
    ``||cmd_xy||`` exceeds ``terrain_cap_band_frac`` times that cap (probe,
    sprint, unsettled and just-pushed steps excluded, as in the speed band);
    error is ``||cmd_xy - v_xy||``. Read by the per-terrain speed-cap
    curriculum. False (default) = off."""
    terrain_cap_band_frac: float = 0.75
    headroom_payload_mps: float = 0.0
    """Condition headroom: on ``headroom_terrains``, the forward command of an
    env is held at most at ``cap_x - headroom_payload_mps * payload_kg /
    headroom_payload_ref_kg - headroom_row_mps * row_difficulty`` (xy scaled
    together, at every resample and step), so envs under payload and harder
    rows are asked, and scored, for a speed they can hold. Speed-exam, sprint
    and probe envs are left alone. Payload is read from the
    ``headroom_payload_event`` term (``whole_body_payload``), row difficulty
    from :func:`terrain_difficulty`. Both 0 (default) = off."""
    headroom_payload_ref_kg: float = 15.0
    headroom_row_mps: float = 0.0
    headroom_terrains: tuple[str, ...] = ("flat",)
    headroom_payload_event: str = "payload"
    headroom_heavy_kg: float = 10.0
    """``hroom_pay_*`` metrics: steps of envs carrying at least this payload."""
    headroom_hard_row: float = 0.5
    """``hroom_row_*`` metrics: steps of envs at this row difficulty or above."""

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


class EpisodeContinuationCommand(CommandTerm):
    """Episode state continuation and start ramp (HOUND, arXiv 2312.17507, Sec. III-E.3).

    HOUND starts 25% of episodes from the previous episode's final state, with
    the new velocity command at most 2 m/s from the old one, and ramps the
    command up over the first second of the other 75% (which start from rest),
    so the policy learns abrupt accelerations and decelerations at speed
    instead of always accelerating from a stop.

    Two hooks, because mjlab's ``_reset_idx`` runs
    curriculum -> ``sim.reset`` -> scene / reset events -> obs / action resets ->
    command resets:

    * :meth:`capture` (from the ``curriculums.episode_continuation`` term, i.e.
      BEFORE ``sim.reset`` wipes the state) decides per resetting env whether
      its next episode continues, and stores the exact terminal state.
    * :meth:`reset` (command manager, AFTER the reset events and the obs/action
      resets; this term must come after ``twist`` in ``cfg.commands``) writes
      it back.

    Carried over, for continuing envs:

    * the generalized coordinates as the simulator stores them: free-joint
      qpos/qvel and every joint's qpos/qvel. The base is moved to its (possibly
      new) tile origin with its height above the wheels kept, so the wheels land
      on the flat tile; orientation, every velocity and the joint state are
      unchanged;
    * every obs group's history buffer (frames and push counts), so the actor
      sees an unbroken 6-frame history, as on hardware;
    * the action manager's action / prev / prev-prev, so the ``actions`` obs
      term and the action-rate penalties see the real previous action.

    Not carried over: the actuators' command-delay buffers (1-4 physics steps
    on the legs; refilled by the first new action) and the solver warm start.

    Only valid, stable endings continue: a time-out at full episode length
    (never a failure, never a manual ``env.reset()``), on a
    ``terrain_names`` column, upright within ``max_tilt_deg`` and with the four
    axles level within ``max_axle_height_spread`` (the robot stands on level
    ground, so a flat tile keeps every wheel on the ground).

    Commands: ``twist`` resamples as usual; for a continuing env each of the
    x / y commands is then moved to within ``max_cmd_change`` of the previous
    episode's command, never beyond the larger of the current range and the
    fresh sample (probe lanes keep their margin). Yaw is not limited. Every
    other episode ramps its x / y command linearly from 0 over ``ramp_time_s``
    (body-frame target held; world-frame commands scaled after twist rotates
    them); a twist resample during the ramp ends it.

    ``command`` is ``[N, 1]``: 1 while the episode is a continuation. No obs
    term reads it, and with no ``ranges`` it never reaches deploy.yaml.
    """

    cfg: EpisodeContinuationCommandCfg

    def __init__(self, cfg: EpisodeContinuationCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        n, dev = self.num_envs, self.device
        idx = self.robot.data.indexing
        nj = self.robot.data.joint_pos.shape[1]
        self._pending = torch.zeros(n, dtype=torch.bool, device=dev)
        self._continued = torch.zeros(n, dtype=torch.bool, device=dev)
        self._root_q = torch.zeros(n, len(idx.free_joint_q_adr), device=dev)
        self._root_v = torch.zeros(n, len(idx.free_joint_v_adr), device=dev)
        self._joint_q = torch.zeros(n, nj, device=dev)
        self._joint_v = torch.zeros(n, nj, device=dev)
        self._base_above_ground = torch.zeros(n, device=dev)
        self._prev_cmd = torch.zeros(n, 3, device=dev)
        self._hist: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = {}
        self._act: tuple[torch.Tensor, ...] | None = None
        self._ramp_active = torch.zeros(n, dtype=torch.bool, device=dev)
        self._ramp_target = torch.zeros(n, 2, device=dev)
        self._ramp_counter = torch.zeros(n, dtype=torch.long, device=dev)
        self._axle_ids, _ = self.robot.find_sites(cfg.axle_site_expr)
        if len(self._axle_ids) != 4:
            raise ValueError(f"expected 4 axle sites for {cfg.axle_site_expr!r}, got {len(self._axle_ids)}")
        self._cos_tilt = math.cos(math.radians(cfg.max_tilt_deg))
        self._allowed_cols = self._terrain_columns(env)
        self._checked = False
        self.metrics["continued"] = torch.zeros(n, device=dev)

    def __str__(self) -> str:
        c = self.cfg
        return (
            "EpisodeContinuationCommand:\n"
            f"\tcontinue prob: {c.continue_prob}, max cmd change: {c.max_cmd_change} m/s\n"
            f"\tstart ramp: {c.ramp_time_s} s, terrains: {c.terrain_names}"
        )

    @property
    def command(self) -> torch.Tensor:
        return self._continued.float().unsqueeze(-1)

    @property
    def twist(self) -> XTerraVelocityCommand:
        return self._env.command_manager.get_term(self.cfg.twist_command_name)

    def _terrain_columns(self, env: ManagerBasedRlEnv) -> torch.Tensor | None:
        """Allowed terrain column ids; None = any (no curriculum terrain grid)."""
        gen = getattr(getattr(env.cfg.scene, "terrain", None), "terrain_generator", None)
        if gen is None or not gen.curriculum:
            return None
        names = list(gen.sub_terrains.keys())
        missing = [t for t in self.cfg.terrain_names if t not in names]
        if missing:
            raise ValueError(f"terrain_names {missing} not in sub_terrains {names}")
        return torch.tensor([names.index(t) for t in self.cfg.terrain_names], device=self.device)

    def _check_managers(self) -> None:
        """Once: this term resets after twist, and no obs term has a delay buffer."""
        if self._checked:
            return
        cm = self._env.command_manager
        names = list(cm.active_terms)
        mine = next(k for k in names if cm.get_term(k) is self)
        if names.index(self.cfg.twist_command_name) > names.index(mine):
            raise ValueError("the continuation command term must come after the twist term in cfg.commands")
        om = self._env.observation_manager
        delayed = [(g, t) for g, bufs in om._group_obs_term_delay_buffer.items() for t in bufs]
        if delayed:
            raise ValueError(f"episode continuation does not carry obs delay buffers: {delayed}")
        self._checked = True

    # ------------------------------------------------------------ capture
    @torch.no_grad()
    def capture(self, env_ids: torch.Tensor | slice) -> dict[str, float]:
        """Decide continuation for the resetting envs and store their terminal state."""
        self._check_managers()
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        self._pending[env_ids] = False
        if len(env_ids) == 0:
            return {"eligible_frac": 0.0, "continue_frac": 0.0}
        tm = self._env.termination_manager
        ok = tm.time_outs[env_ids] & ~tm.terminated[env_ids]
        # The termination buffers keep the last step's values, so a manual
        # ``env.reset()`` would read stale time-outs: require the full length.
        ok &= self._env.episode_length_buf[env_ids] >= self._env.max_episode_length
        if self._allowed_cols is not None:
            cols = self._env.scene.terrain.terrain_types[env_ids].long()
            ok &= torch.isin(cols, self._allowed_cols)
        data = self.robot.data
        ok &= -data.projected_gravity_b[env_ids, 2] >= self._cos_tilt
        axle_z = data.site_pos_w[env_ids][:, self._axle_ids, 2]
        ok &= (axle_z.max(-1).values - axle_z.min(-1).values) <= self.cfg.max_axle_height_spread
        cont = ok & (torch.rand(len(env_ids), device=self.device) < self.cfg.continue_prob)
        ids = env_ids[cont]
        if len(ids) > 0:
            idx = data.indexing
            self._root_q[ids] = data.data.qpos[ids][:, idx.free_joint_q_adr]
            self._root_v[ids] = data.data.qvel[ids][:, idx.free_joint_v_adr]
            self._joint_q[ids] = data.joint_pos[ids]
            self._joint_v[ids] = data.joint_vel[ids]
            ground = axle_z[cont].mean(-1) - self.cfg.wheel_radius
            self._base_above_ground[ids] = self._root_q[ids, 2] - ground
            self._prev_cmd[ids] = self.twist.vel_command_b[ids]
            om = self._env.observation_manager
            for g, bufs in om._group_obs_term_history_buffer.items():
                for t, buf in bufs.items():
                    if buf._buffer is None:
                        continue
                    if (g, t) not in self._hist:
                        self._hist[(g, t)] = (torch.zeros_like(buf._buffer), torch.zeros_like(buf._num_pushes))
                    frames, pushes = self._hist[(g, t)]
                    frames[:, ids] = buf._buffer[:, ids]
                    pushes[ids] = buf._num_pushes[ids]
            am = self._env.action_manager
            src = (am._action, am._prev_action, am._prev_prev_action)
            if self._act is None:
                self._act = tuple(torch.zeros_like(a) for a in src)
            for dst, a in zip(self._act, src):
                dst[ids] = a[ids]
            self._pending[ids] = True
        return {"eligible_frac": ok.float().mean().item(), "continue_frac": cont.float().mean().item()}

    # -------------------------------------------------------------- reset
    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        extras = super().reset(env_ids)  # metrics + timer; _resample_command is a no-op
        assert isinstance(env_ids, torch.Tensor)
        cont = self._pending[env_ids]
        ids, fresh = env_ids[cont], env_ids[~cont]
        self._pending[env_ids] = False
        self._continued[env_ids] = cont
        self.metrics["continued"][env_ids] = cont.float()
        self._ramp_active[env_ids] = False
        if len(ids) > 0:
            self._restore(ids)
        if self.cfg.ramp_time_s > 0.0 and len(fresh) > 0:
            twist = self.twist
            self._ramp_active[fresh] = True
            self._ramp_target[fresh] = twist.vel_command_b[fresh, :2]
            self._ramp_counter[fresh] = twist.command_counter[fresh]
        return extras

    @torch.no_grad()
    def _restore(self, ids: torch.Tensor) -> None:
        data = self.robot.data
        idx = data.indexing
        root_q = self._root_q[ids].clone()
        origin = self._env.scene.env_origins[ids]
        root_q[:, :2] = origin[:, :2]
        root_q[:, 2] = origin[:, 2] + self._base_above_ground[ids]
        rows = ids.unsqueeze(-1)
        data.data.qpos[rows, idx.free_joint_q_adr.unsqueeze(0)] = root_q
        data.data.qvel[rows, idx.free_joint_v_adr.unsqueeze(0)] = self._root_v[ids]
        self.robot.write_joint_state_to_sim(self._joint_q[ids], self._joint_v[ids], env_ids=ids)

        om = self._env.observation_manager
        for (g, t), (frames, pushes) in self._hist.items():
            buf = om._group_obs_term_history_buffer[g][t]
            buf._buffer[:, ids] = frames[:, ids]
            buf._num_pushes[ids] = pushes[ids]
        if self._act is not None:
            am = self._env.action_manager
            for dst, a in zip((am._action, am._prev_action, am._prev_prev_action), self._act):
                dst[ids] = a[ids]
        self._limit_command_change(ids)

    def _limit_command_change(self, ids: torch.Tensor) -> None:
        twist = self.twist
        new = twist.vel_command_b[ids, :2]
        prev = self._prev_cmd[ids, :2]
        d = self.cfg.max_cmd_change
        out = prev + torch.clamp(new - prev, -d, d)
        r = twist.cfg.ranges
        lo = torch.tensor([r.lin_vel_x[0], r.lin_vel_y[0]], device=self.device)
        hi = torch.tensor([r.lin_vel_x[1], r.lin_vel_y[1]], device=self.device)
        out = torch.maximum(torch.minimum(out, torch.maximum(new, hi)), torch.minimum(new, lo))
        changed = (out != new).any(-1)
        if changed.any():
            c = ids[changed]
            # The limited command is a moving body-frame command: twist's update
            # must neither zero it (standing) nor rebuild it from the world frame.
            twist.vel_command_b[c, :2] = out[changed]
            twist.is_standing_env[c] = False
            twist.is_world_env[c] = False
            twist.vel_command_w[c] = twist.vel_command_b[c]

    # ------------------------------------------------------------- update
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        pass

    def _update_command(self) -> None:
        if not self._ramp_active.any():
            return
        twist = self.twist
        active = self._ramp_active & (twist.command_counter == self._ramp_counter)
        t = self._env.episode_length_buf.float() * self._env.step_dt
        frac = torch.clamp(t / self.cfg.ramp_time_s, 0.0, 1.0)
        world = twist.is_world_env
        body_ids = (active & ~world).nonzero(as_tuple=False).flatten()
        world_ids = (active & world).nonzero(as_tuple=False).flatten()
        twist.vel_command_b[body_ids, :2] = self._ramp_target[body_ids] * frac[body_ids].unsqueeze(-1)
        twist.vel_command_b[world_ids, :2] *= frac[world_ids].unsqueeze(-1)
        self._ramp_active &= active & (frac < 1.0)

    def _update_metrics(self) -> None:
        pass


@dataclass(kw_only=True)
class EpisodeContinuationCommandCfg(CommandTermCfg):
    """Config for :class:`EpisodeContinuationCommand` (defaults from HOUND Sec. III-E.3)."""

    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    entity_name: str = "robot"
    twist_command_name: str = "twist"
    continue_prob: float = 0.25
    """Probability that an eligible ending continues into the next episode."""
    max_cmd_change: float = 2.0
    """Max |new - previous| per x / y command on a continuation [m/s]."""
    ramp_time_s: float = 1.0
    """Linear x / y command ramp from 0 at the start of every other episode [s]; 0 = off."""
    terrain_names: tuple[str, ...] = ("flat",)
    """Sub-terrains whose robots may continue (placed back on the same flat column)."""
    max_tilt_deg: float = 20.0
    """An ending must be upright within this tilt to continue."""
    max_axle_height_spread: float = 0.03
    """An ending must have the four axles level within this [m] (level ground)."""
    axle_site_expr: str = "^[FR][LR]_axle$"
    wheel_radius: float = 0.086

    def build(self, env: ManagerBasedRlEnv) -> EpisodeContinuationCommand:
        return EpisodeContinuationCommand(self, env)


class ReferenceStateInitCommand(CommandTerm):
    """Reference-state initialisation (RSI; Peng et al., DeepMimic, SIGGRAPH 2018, Sec. 7).

    DeepMimic starts each episode at a state sampled from the reference motion
    instead of a fixed pose: a policy that always starts from rest has to
    discover the high-reward states of a fast, dynamic motion by itself before
    it can learn to stay in them, and it rarely does. Here a share of the
    flat-ground resets start mid-stride in the trajectory optimisation's
    flying trot (``reference_module``, e.g. ``to_rsi_reference.py``) at a speed
    drawn from ``v_range``, and are commanded straight ahead at that speed.

    For a starting env, at a cycle phase ``p`` uniform on [0, 1) and the
    reference bilinear in (speed, the env's payload) on the module's grid:

    * trunk: the reset event's xy position is kept; yaw along the terrain
      column toward its far end (``heading_along_column``) or the reset
      event's; height above the env origin, pitch, forward / vertical velocity
      (rotated by the yaw) and pitch rate come from the reference; roll,
      lateral and yaw rates are 0;
    * joints: thigh and calf angles and speeds, and wheel speeds, from the
      reference; hips at their default angle, at rest; wheel angles unchanged;
    * twist: ``(v, 0, 0)`` in the body frame, flagged as a sprint-lane env (it
      does not certify the speed exam and the under-speed barrier exempts it);
      the continuation term's start ramp is cancelled (the robot is already
      at speed);
    * the action manager's last actions: the actions that put each joint's
      target on the reference (legs: angle; wheels: speed), so the ``actions``
      observation and the action-rate penalties start consistent;
    * ``env._xt_rsi_td_age`` ``[N, 4]``: each leg's time since its touchdown in
      the reference (FL, FR, RL, RR; NaN for other envs), which
      ``rewards._stride_state`` uses to seed the stride clock, so the
      joint-reference reward is in phase from the first step.

    Options (all off by default):

    * ``z_margin``: per terrain name, extra start height [m] at the hardest row
      (scaled by the env's row / (rows - 1)), for terrains whose surface is not
      at the env origin's height (heightfield bumps): the robot is dropped onto
      the terrain instead of being started inside it;
    * ``perturb_*``: uniform noise on the start state's body-frame linear and
      angular velocity and its roll / pitch, so the policy also learns to get
      back onto the gait from states a push would leave it in (DeepMimic's
      perturbation training);
    * ``lag_frac``: that share of the starts is commanded faster than it starts
      (``lag_dv`` above the start speed, up to ``lag_v_max`` and, with
      ``respect_terrain_caps``, the column cap: such starts begin lower), so it
      has to accelerate from the gait instead of only holding it;
    * ``roll_frac``: that share rolls on the wheels instead (default stance,
      wheels at ``v / wheel_radius``), for speeds below the reference grid where
      the robot should drive, not step (the trajectory optimisation's own
      wheels-only solution parks the calves on their hard stop, so it is not
      used as a reference).

    Not started from the reference: envs off ``terrain_names``, envs that
    continue their previous episode (``continuation_command_name``) and the
    speed exam's group. Must come after ``twist`` (and the continuation term)
    in ``cfg.commands``: mjlab resets commands after the reset events and the
    action reset, in dict order. ``command`` is ``[N, 1]``: 1 while the
    episode started from the reference; no obs term reads it, and with no
    ``ranges`` it never reaches deploy.yaml.
    """

    cfg: ReferenceStateInitCommandCfg

    def __init__(self, cfg: ReferenceStateInitCommandCfg, env: ManagerBasedRlEnv) -> None:
        import importlib  # noqa: PLC0415

        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        n, dev = self.num_envs, self.device
        ref = importlib.import_module(cfg.reference_module)
        self._v = torch.tensor(ref.V_GRID, dtype=torch.float32, device=dev)
        self._kg = torch.tensor(ref.KG_GRID, dtype=torch.float32, device=dev)
        self._period = torch.tensor(ref.PERIOD, dtype=torch.float32, device=dev)  # [K, V]
        self._base = torch.tensor(ref.BASE, dtype=torch.float32, device=dev)  # [K, V, 5, P]
        self._legs = torch.tensor(ref.LEGS, dtype=torch.float32, device=dev)  # [K, V, 4, 5, P]
        lo, hi = cfg.v_range
        if not (float(self._v[0]) <= lo <= hi <= float(self._v[-1])):
            raise ValueError(f"v_range {cfg.v_range} outside the reference grid {ref.V_GRID}")
        names = list(self.robot.joint_names)
        legs = ("FL", "FR", "RL", "RR")
        self._hip = torch.tensor([names.index(f"{g}_hip_joint") for g in legs], device=dev)
        self._thigh = torch.tensor([names.index(f"{g}_thigh_joint") for g in legs], device=dev)
        self._calf = torch.tensor([names.index(f"{g}_calf_joint") for g in legs], device=dev)
        self._wheel = torch.tensor([names.index(f"{g}_wheel_joint") for g in legs], device=dev)
        self._active = torch.zeros(n, dtype=torch.bool, device=dev)
        env._xt_rsi_td_age = torch.full((n, 4), float("nan"), device=dev)
        self._checked = False
        self.metrics["rsi"] = torch.zeros(n, device=dev)
        self.metrics["rsi_v"] = torch.zeros(n, device=dev)
        self.metrics["rsi_lag"] = torch.zeros(n, device=dev)
        self.metrics["rsi_roll"] = torch.zeros(n, device=dev)
        gen = getattr(getattr(env.cfg.scene, "terrain", None), "terrain_generator", None)
        cols = list(gen.sub_terrains) if gen is not None else []
        unknown = (set(cfg.terrain_names) | set(cfg.z_margin) | set(cfg.roll_terrain_names)) - set(cols)
        if cols and unknown:
            raise ValueError(f"RSI terrains {sorted(unknown)} not in the terrain grid {cols}")
        self._z_margin_col = torch.tensor([float(cfg.z_margin.get(c, 0.0)) for c in cols] or [0.0], device=dev)
        self._num_rows = int(gen.num_rows) if gen is not None else 1

    def __str__(self) -> str:
        c = self.cfg
        return (
            "ReferenceStateInitCommand:\n"
            f"\tprob: {c.prob}, speed: {c.v_range} m/s, terrains: {c.terrain_names}\n"
            f"\tz margin: {c.z_margin}, lag: {c.lag_frac} (+{c.lag_dv} up to {c.lag_v_max} m/s)\n"
            f"\tperturb lin {c.perturb_lin_vel} ang {c.perturb_ang_vel} roll/pitch {c.perturb_roll_pitch}\n"
            f"\treference: {c.reference_module}"
        )

    @property
    def command(self) -> torch.Tensor:
        return self._active.float().unsqueeze(-1)

    @property
    def twist(self) -> XTerraVelocityCommand:
        return self._env.command_manager.get_term(self.cfg.twist_command_name)

    def _check_order(self) -> None:
        """Once: this term resets after twist and the continuation term."""
        if self._checked:
            return
        cm = self._env.command_manager
        names = list(cm.active_terms)
        mine = next(k for k in names if cm.get_term(k) is self)
        for before in (self.cfg.twist_command_name, self.cfg.continuation_command_name):
            if before is not None and before in names and names.index(before) > names.index(mine):
                raise ValueError(f"the RSI command term must come after {before!r} in cfg.commands")
        self._checked = True

    # ---------------------------------------------------------- reference
    def lookup(
        self, v: torch.Tensor, kg: torch.Tensor, phase: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reference at speed ``v``, payload ``kg`` and cycle ``phase`` (each
        ``[M]``): bilinear in (kg, v) on the grid (clamped), linear in phase
        (wrapping). Returns (period [M], base [M, 5], legs [M, 4, 5])."""

        def bracket(x, g):
            x = torch.clamp(x, float(g[0]), float(g[-1]))
            i = torch.searchsorted(g, x.contiguous(), right=True).clamp(1, g.numel() - 1)
            return i - 1, i, (x - g[i - 1]) / (g[i] - g[i - 1])

        k0, k1, wk = bracket(kg, self._kg)
        i0, i1, wv = bracket(v, self._v)
        P = self._base.shape[-1]
        pos = torch.remainder(phase, 1.0) * P
        p0 = pos.floor().long() % P
        p1 = (p0 + 1) % P
        wp = pos - pos.floor()

        def at_phase(a: torch.Tensor) -> torch.Tensor:  # [M, ..., P] -> [M, ...]
            shape = (-1,) + (1,) * (a.dim() - 2)
            g0 = a.gather(-1, p0.view(shape + (1,)).expand(*a.shape[:-1], 1))[..., 0]
            g1 = a.gather(-1, p1.view(shape + (1,)).expand(*a.shape[:-1], 1))[..., 0]
            return g0 * (1.0 - wp.view(shape)) + g1 * wp.view(shape)

        def blend(t: torch.Tensor) -> torch.Tensor:  # [K, V, ..., P] -> [M, ...]
            shape = (-1,) + (1,) * (t.dim() - 3)
            wk_, wv_ = wk.view(shape), wv.view(shape)
            lo_k = at_phase(t[k0, i0]) * (1.0 - wv_) + at_phase(t[k0, i1]) * wv_
            hi_k = at_phase(t[k1, i0]) * (1.0 - wv_) + at_phase(t[k1, i1]) * wv_
            return lo_k * (1.0 - wk_) + hi_k * wk_

        pr = self._period
        per = (pr[k0, i0] * (1.0 - wv) + pr[k0, i1] * wv) * (1.0 - wk) + (pr[k1, i0] * (1.0 - wv) + pr[k1, i1] * wv) * wk
        return per, blend(self._base), blend(self._legs)

    def _v_hi(self, ids: torch.Tensor) -> torch.Tensor:
        """``[M]`` top start speed: ``v_range``'s, or with ``respect_terrain_caps``
        the lowest of it, the fleet's forward cap (the speed curriculum's
        ``twist.ranges.lin_vel_x``) and the twist command's cap of the env's
        terrain cell (:meth:`XTerraVelocityCommand.terrain_speed_cap`: column,
        and row band where banded; uncapped cells have none)."""
        hi = torch.full((ids.numel(),), float(self.cfg.v_range[1]), device=self.device)
        if not self.cfg.respect_terrain_caps:
            return hi
        hi = hi.clamp(max=float(self.twist.cfg.ranges.lin_vel_x[1]))
        cap = self.twist.terrain_speed_cap(ids)
        return hi if cap is None else torch.minimum(hi, cap)

    # -------------------------------------------------------------- reset
    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        extras = super().reset(env_ids)  # metrics + timer; _resample_command is a no-op
        self._check_order()
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids if env_ids is not None else slice(None)]
        from .domain_randomization import speed_exam_env_mask, terrain_column_mask  # noqa: PLC0415

        self._active[env_ids] = False
        self._env._xt_rsi_td_age[env_ids] = float("nan")
        self.metrics["rsi"][env_ids] = 0.0
        self.metrics["rsi_v"][env_ids] = 0.0
        self.metrics["rsi_lag"][env_ids] = 0.0
        self.metrics["rsi_roll"][env_ids] = 0.0
        if env_ids.numel() == 0 or self.cfg.prob <= 0.0:
            return extras
        ok = terrain_column_mask(self._env, env_ids, tuple(self.cfg.terrain_names))
        ok &= ~speed_exam_env_mask(self._env, env_ids)
        cm = self._env.command_manager
        cont_name = self.cfg.continuation_command_name
        cont = cm.get_term(cont_name) if cont_name is not None and cont_name in cm.active_terms else None
        if cont is not None:
            ok &= ~cont._continued[env_ids]
        trot_ok = ok & (self._v_hi(env_ids) >= self.cfg.v_range[0])
        roll_ok = torch.zeros_like(ok)
        if self.cfg.roll_frac > 0.0:
            roll_ok = ok & terrain_column_mask(self._env, env_ids, tuple(self.cfg.roll_terrain_names))
        n = env_ids.numel()
        go = (trot_ok | roll_ok) & (torch.rand(n, device=self.device) < self.cfg.prob)
        roll = roll_ok & ((torch.rand(n, device=self.device) < self.cfg.roll_frac) | ~trot_ok)
        ids = env_ids[go]
        if ids.numel() > 0:
            self._start(ids, cont, roll[go])
        return extras

    @torch.no_grad()
    def _start(self, ids: torch.Tensor, cont: EpisodeContinuationCommand | None,
               roll: torch.Tensor | None = None) -> None:
        from mjlab.utils.lab_api.math import quat_apply, quat_mul, yaw_quat  # noqa: PLC0415

        from .domain_randomization import payload_kg  # noqa: PLC0415

        m, dev = ids.numel(), self.device
        lo = self.cfg.v_range[0]
        v_hi = self._v_hi(ids)
        # lagging starts: commanded dv faster than they start, the command no faster than the cap
        lag = torch.rand(m, device=dev) < self.cfg.lag_frac
        dv = self.cfg.lag_dv[0] + torch.rand(m, device=dev) * (self.cfg.lag_dv[1] - self.cfg.lag_dv[0])
        top = torch.where(lag, torch.clamp(v_hi - dv, min=lo), v_hi)
        v = lo + torch.rand(m, device=dev) * (top - lo)
        kg_all = payload_kg(self._env, self.cfg.payload_event)
        kg = kg_all[ids].to(dev).float() if kg_all is not None else torch.zeros(m, device=dev)
        phase = torch.rand(m, device=dev)
        period, base, legs = self.lookup(v, kg, phase)  # [M], [M, 5], [M, 4, 5]
        data = self.robot.data
        if roll is not None and bool(roll.any()):
            # wheels-only rolling: default stance and height, level, wheels at v / r, legs still
            # no faster than the column cap either (a scratch run starts at a 0.5 m/s cap)
            r_lo = torch.clamp(v_hi, max=float(self.cfg.roll_v_range[0]))
            r_hi = torch.clamp(torch.where(lag, torch.maximum(v_hi - dv, r_lo), v_hi), max=float(self.cfg.roll_v_range[1]))
            v = torch.where(roll, r_lo + torch.rand(m, device=dev) * (r_hi - r_lo), v)
            dflt = data.default_joint_pos[ids]
            stance = torch.stack([dflt[:, self._thigh], dflt[:, self._calf]], -1)  # [M, 4, 2]
            leg_roll = torch.cat([stance, torch.zeros_like(stance),
                                  (v / self.cfg.wheel_radius)[:, None, None].expand(m, 4, 1)], -1)
            base_roll = torch.stack([data.default_root_state[ids, 2], torch.zeros_like(v), v,
                                     torch.zeros_like(v), torch.zeros_like(v)], -1)
            legs = torch.where(roll[:, None, None], leg_roll, legs)
            base = torch.where(roll[:, None], base_roll, base)

        # trunk: the reset event's xy; height, pitch and velocities from the reference
        zero = torch.zeros_like(v)
        yaw = yaw_quat(data.root_link_quat_w[ids])
        gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
        if self.cfg.heading_along_column and gen is not None and gen.curriculum:
            # Rows (difficulty levels) run along world x, so a column is a strip along x:
            # head toward its far end, so the sprint stays on the start column.
            rows = self._env.scene.terrain.terrain_levels[ids].float()
            ang = torch.where(rows < 0.5 * (gen.num_rows - 1), zero, torch.full_like(v, math.pi))
            ang = ang + (2.0 * torch.rand(m, device=dev) - 1.0) * self.cfg.heading_jitter
            yaw = torch.stack([torch.cos(0.5 * ang), zero, zero, torch.sin(0.5 * ang)], -1)
        c = self.cfg

        def noise(half_range: float) -> torch.Tensor:
            return (2.0 * torch.rand(m, device=dev) - 1.0) * float(half_range)

        half = 0.5 * (base[:, 1] + noise(c.perturb_roll_pitch[1]))
        pitch_q = torch.stack([torch.cos(half), zero, torch.sin(half), zero], -1)
        half = 0.5 * noise(c.perturb_roll_pitch[0])
        roll_q = torch.stack([torch.cos(half), torch.sin(half), zero, zero], -1)
        quat = quat_mul(quat_mul(yaw, pitch_q), roll_q)
        pos = data.root_link_pos_w[ids].clone()
        pos[:, 2] = self._env.scene.env_origins[ids, 2] + base[:, 0]
        terrain = getattr(self._env.scene, "terrain", None)
        if getattr(terrain, "terrain_types", None) is not None and self._num_rows > 1:
            frac = terrain.terrain_levels[ids].float() / float(self._num_rows - 1)
            pos[:, 2] += self._z_margin_col[terrain.terrain_types[ids]] * frac
        dl, da = c.perturb_lin_vel, c.perturb_ang_vel
        lin_b = torch.stack([base[:, 2] + noise(dl[0]), noise(dl[1]), base[:, 3] + noise(dl[2])], -1)
        ang_b = torch.stack([noise(da[0]), base[:, 4] + noise(da[1]), noise(da[2])], -1)
        lin = quat_apply(yaw, lin_b)
        ang = quat_apply(yaw, ang_b)
        self.robot.write_root_state_to_sim(torch.cat([pos, quat, lin, ang], -1), env_ids=ids)

        jp = data.joint_pos[ids].clone()
        jv = torch.zeros_like(jp)
        jp[:, self._hip] = data.default_joint_pos[ids][:, self._hip]
        jp[:, self._thigh] = legs[:, :, 0]
        jp[:, self._calf] = legs[:, :, 1]
        jv[:, self._thigh] = legs[:, :, 2]
        jv[:, self._calf] = legs[:, :, 3]
        jv[:, self._wheel] = legs[:, :, 4]
        self.robot.write_joint_state_to_sim(jp, jv, env_ids=ids)

        # last actions: the targets on the reference (legs: angle, wheels: speed)
        target = jp.clone()
        target[:, self._wheel] = jv[:, self._wheel]
        am = self._env.action_manager
        raw = []
        for name in am.active_terms:
            term = am.get_term(name)
            off, sc = term._offset, term._scale
            off = off[ids] if torch.is_tensor(off) and off.dim() == 2 else off
            sc = sc[ids] if torch.is_tensor(sc) and sc.dim() == 2 else sc
            raw.append((target[:, term._target_ids] - off) / sc)
        a = torch.cat(raw, -1)
        for buf in (am._action, am._prev_action, am._prev_prev_action):
            buf[ids] = a

        # command: straight ahead at the reference speed, in the sprint lane
        tw = self.twist
        v_cmd = torch.where(lag, torch.minimum(torch.clamp(v + dv, max=c.lag_v_max), torch.maximum(v_hi, v)), v)
        cmd = torch.stack([v_cmd, zero, zero], -1)
        tw.vel_command_b[ids] = cmd
        tw.vel_command_w[ids] = cmd
        for flag in ("is_standing_env", "is_heading_env", "is_world_env", "is_probe_env", "is_atcap_env",
                     "is_lowspeed_env", "is_axis_only_env"):
            buf = getattr(tw, flag, None)
            if buf is not None:
                buf[ids] = False
        tw.is_sprint_env[ids] = True
        if cont is not None:
            cont._ramp_active[ids] = False

        # stride clock: FL / RR touched down phase x period ago, FR / RL half a cycle earlier
        age_a = phase * period
        age_b = torch.remainder(phase + 0.5, 1.0) * period
        age = torch.stack([age_a, age_b, age_b, age_a], -1)
        if roll is not None:  # rolling: every wheel down, no stride to seed
            age = torch.where(roll[:, None], torch.full_like(age, float("nan")), age)
        self._env._xt_rsi_td_age[ids] = age
        self._active[ids] = True
        self.metrics["rsi"][ids] = 1.0
        self.metrics["rsi_v"][ids] = v
        self.metrics["rsi_lag"][ids] = (v_cmd - v).clamp_min(0.0)
        self.metrics["rsi_roll"][ids] = roll.float() if roll is not None else 0.0

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        pass

    def _update_command(self) -> None:
        pass

    def _update_metrics(self) -> None:
        pass


@dataclass(kw_only=True)
class ReferenceStateInitCommandCfg(CommandTermCfg):
    """Config for :class:`ReferenceStateInitCommand`."""

    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    entity_name: str = "robot"
    twist_command_name: str = "twist"
    continuation_command_name: str | None = "continuation"
    reference_module: str = "xterra_loco.mjlab.tasks.velocity.config.dhav1w.to_rsi_reference"
    prob: float = 0.5
    """Probability that an eligible reset starts from the reference."""
    v_range: tuple[float, float] = (5.0, 7.5)
    """Speed [m/s] of a reference start, uniform; inside the module's ``V_GRID``."""
    terrain_names: tuple[str, ...] = ("flat",)
    """Sub-terrain columns whose resets may start from the reference (the
    reference is a planar gait on level ground at the env origin's height)."""
    heading_along_column: bool = True
    """Point a reference start along its terrain column (world +x or -x, toward
    the column's far end) instead of the reset event's yaw, so a run at 5-7.5 m/s
    stays on the start column; off without a curriculum terrain grid."""
    heading_jitter: float = 0.15
    """Uniform yaw jitter [rad] around the column direction."""
    payload_event: str = "payload"
    z_margin: dict[str, float] = field(default_factory=dict)
    """Per terrain name: extra start height [m] at the hardest row, scaled by
    row / (rows - 1); for heightfields whose surface is off the origin's height."""
    perturb_lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Half-ranges [m/s] of uniform noise on the body-frame x, y, z start velocity."""
    perturb_ang_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Half-ranges [rad/s] of uniform noise on the roll, pitch, yaw rates."""
    perturb_roll_pitch: tuple[float, float] = (0.0, 0.0)
    """Half-ranges [rad] of uniform noise on the start roll and pitch."""
    lag_frac: float = 0.0
    """Share of the starts commanded faster than their start speed (never above
    ``lag_v_max`` or, with ``respect_terrain_caps``, the column cap)."""
    lag_dv: tuple[float, float] = (0.5, 1.5)
    """Command minus start speed [m/s] of a lagging start, uniform."""
    lag_v_max: float = 7.5
    """Highest command [m/s] of a lagging start."""
    roll_frac: float = 0.0
    """Share of the starts (where both apply) that roll on the wheels instead of
    starting on the reference gait: default stance and height, level, wheels at
    ``v / wheel_radius``, legs still, ``v`` uniform on ``roll_v_range`` (clipped to
    the column cap). Envs on ``roll_terrain_names`` that cannot start on the gait
    (off ``terrain_names``, or capped below ``v_range``) always roll. Lagging starts
    apply to them too (a 3 m/s roll commanded 4.5 m/s practises the roll-to-trot
    change). No stride clock is seeded (every wheel is down)."""
    roll_v_range: tuple[float, float] = (1.0, 3.4)
    roll_terrain_names: tuple[str, ...] = ("flat",)
    wheel_radius: float = 0.086
    respect_terrain_caps: bool = False
    """Start no faster than the fleet's forward cap (``twist.ranges.lin_vel_x``,
    set by the speed curriculum) and the twist command's cap of the env's
    terrain cell (column, and row band where banded); a cell capped below
    ``v_range``'s bottom gets only rolling starts (on ``roll_terrain_names``,
    else none)."""

    def build(self, env: ManagerBasedRlEnv) -> ReferenceStateInitCommand:
        return ReferenceStateInitCommand(self, env)
