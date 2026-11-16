"""Robustness stage (``highspeed_stride_robust``): failure terminations, thigh-driven
stroke shaping, problem-statement disturbances and fall-gated curricula.

Everything here is training-side (rewards, events, terminations, curricula). The
actor's observations, the actions and the deploy contract are untouched.

Lanes
    ``robust_lane(env, frac)`` marks a fixed ``frac`` of the envs as the ROBUST
    lane; the rest keep the previous stage's world. The hardened disturbances
    (payload COM box, push lever arm and full-size pushes at speed) apply to the
    robust lane only, scaled by one severity ``s`` in [0, 1] (``robust_severity``).
    README: "Randomise too hard and the policy hedges across every world you
    showed it, which means slow"; rith-run's Speed4 lost 0.4-0.6 m/s when the
    whole fleet was hardened. The nominal lane is also the control group that
    the severity gate is measured against.

Terminations
    ``self_contact_ramped``: any self-collision ends the episode (PS: "No self
    collisions"). The termination probability per contact step ramps from
    ``p_start`` to 1 over ``ramp_steps`` (stochastic terminations as in
    Constraints-as-Terminations, Chane-Sane et al. 2024), so a warm-started
    policy that still touches is not cut at every start.

Rewards
    ``thigh_stroke_share``, ``calf_speed_over_reserve``: move the stance stroke
    from the knee to the thigh joint, only above the wheels' rolling limit.

Events
    ``payload_com_lanes``, ``lateral_point_push``, ``wheel_rolling_softness``.

Curricula
    ``terrain_levels_fall_gated``, ``column_speed_caps_gated``, ``robust_severity``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.events import apply_body_impulse as _apply_body_impulse
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .domain_randomization import constant_yaw_moment, pseudo_inertia_with_zero_frac
from .rewards import _stance, speed_gate

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_GOLDEN = 0.6180339887498949


# --------------------------------------------------------------------------- #
# Lanes and severity                                                           #
# --------------------------------------------------------------------------- #
def robust_lane(env: "ManagerBasedRlEnv", frac: float) -> torch.Tensor:
    """``[num_envs]`` bool, fixed for the run: True for the robust lane.

    A golden-ratio hash of the env index, so the lane is spread evenly over the
    terrain columns and rows whatever order the terrain assigns them in.
    """
    cache = getattr(env, "_xt_robust_lane", None)
    if cache is None or cache[0] != float(frac):
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.float64)
        mask = torch.remainder(ids * _GOLDEN, 1.0) < float(frac)
        env._xt_robust_lane = (float(frac), mask)
        return mask
    return cache[1]


def severity(env: "ManagerBasedRlEnv") -> float:
    """Current robust-lane severity in [0, 1] (0 until ``robust_severity`` runs)."""
    return float(getattr(env, "_xt_robust_sev", 0.0))


def _lerp(a: tuple[float, float], b: tuple[float, float], s: float) -> tuple[float, float]:
    return (a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]))


# --------------------------------------------------------------------------- #
# Terminations                                                                 #
# --------------------------------------------------------------------------- #
def self_contact_ramped(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "self_contact",
    force_threshold: float = 1.0,
    p_start: float = 0.2,
    ramp_steps: int = 7200,
) -> torch.Tensor:
    """End the episode on a self-collision (leg on leg, wheel on wheel, leg on trunk).

    The contact test is rith-run's ``terminations.self_contact`` (Sprint9, where
    it cut same-side wheel contacts from 9 of 14 hidden-gate cases to 3): any
    slot of the ``self_contact`` sensor above ``force_threshold`` N, over the
    sensor history when it has one (set ``history_length`` >= decimation so
    every physics substep is covered).

    A contact step terminates with probability ``p``, which ramps linearly from
    ``p_start`` to 1.0 over ``ramp_steps`` env steps (7200 = 300 iterations of
    24). From then on every self-contact is a failure.
    """
    data = env.scene[sensor_name].data
    f = getattr(data, "force_history", None)
    if f is None:
        f = data.force
    if force_threshold > 0.0 and f is not None:
        hit = (torch.linalg.norm(f, dim=-1) > force_threshold).flatten(1).any(dim=1)
    else:
        hit = (data.found > 0).flatten(1).any(dim=1)
    r = min(max(int(env.common_step_counter) / max(int(ramp_steps), 1), 0.0), 1.0)
    p = float(p_start) + (1.0 - float(p_start)) * r
    if p >= 1.0:
        return hit
    return hit & (torch.rand(hit.shape, device=hit.device) < p)


def self_contact_any(
    env: "ManagerBasedRlEnv", sensor_name: str = "self_contact", force_threshold: float = 1.0
) -> torch.Tensor:
    """1 while any self-contact exceeds ``force_threshold`` N (log-only metric)."""
    data = env.scene[sensor_name].data
    f = getattr(data, "force_history", None)
    if f is None:
        f = data.force
    return (torch.linalg.norm(f, dim=-1) > force_threshold).flatten(1).any(dim=1).float()


# --------------------------------------------------------------------------- #
# Rewards: thigh-driven stroke                                                 #
# --------------------------------------------------------------------------- #
def thigh_stroke_share(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    p_floor: float = 20.0,
    v0: float = 3.2,
    v1: float = 4.2,
) -> torch.Tensor:
    """Share of the grounded legs' positive leg power that the THIGH joints deliver.

        share = sum_stance [P_thigh]+ / ( sum_stance ([P_thigh]+ + [P_calf]+) + p_floor )

    with ``P = tau * qd`` (delivered actuator torque), times :func:`speed_gate`.

    Why the thigh. Thigh and calf carry the same motor, the calf behind a 2:1
    reduction: 40 N.m / 19.03 rad/s against 80 N.m / 9.52 rad/s (README). With the
    linear torque-speed droop both peak at the same power (tau_s w_0 / 4 = 190 W,
    at half the no-load speed), but the thigh swings the whole leg (lever ~0.35-
    0.45 m, ~3.5-4 m/s of foot speed at its power peak) and the calf only the
    lower link (<= 0.22 m, ~1 m/s). Measured on rith-run: at 6 m/s (S6 1999) the
    thighs ran at 9 % of their peak power while the calves sat at 85 % of no-load
    speed; the 7.6 m/s policies (Speed3 500) run the stance thigh AT its power
    limit (129 W mean, p95 195 W). The fast gait is thigh-driven; this term pays
    for moving there.

    Why the gate. Below the rolling limit (40 rad/s x 0.086 m = 3.44 m/s) the
    wheels propel and the legs should stay quiet, so the term is 0 up to a
    commanded ``v0`` and full from ``v1`` (the gate every stride term uses).

    A ratio, so it cannot be raised by simply spending more power; ``p_floor``
    [W] keeps it from rewarding noise when the legs are idle.
    ``asset_cfg.joint_ids``: the 12 leg joints in leg order FL, FR, RL, RR
    (hip, thigh, calf each), as for ``stance_leg_power``.
    """
    asset = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    p = (asset.data.qfrc_actuator[:, jids] * asset.data.joint_vel[:, jids]).view(env.num_envs, 4, 3)
    stance = _stance(env, sensor_name)                                  # [B, 4]
    p_thigh = torch.clamp(p[..., 1], min=0.0) * stance
    p_calf = torch.clamp(p[..., 2], min=0.0) * stance
    share = p_thigh.sum(dim=1) / (p_thigh.sum(dim=1) + p_calf.sum(dim=1) + float(p_floor))
    return share * speed_gate(env, command_name, v0, v1)


def calf_speed_over_reserve(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    reserve_frac: float = 0.70,
    no_load_speed: float = 9.52,
    v0: float = 3.2,
    v1: float = 4.2,
) -> torch.Tensor:
    """``sum_legs relu(|qd_calf| / no_load_speed - reserve_frac)^2`` x :func:`speed_gate`.

    At 70 % of the no-load speed the calf motor has 30 % of its stall torque
    left; past it the joint cannot extend against load and the stride stalls
    (rith-run measured the knee at p95 96 % of no-load in swing as the cadence
    limit). Same idea as rith-run's ``calf_speed_reserve`` (stride3 on).
    ``asset_cfg.joint_ids``: the 12 leg joints, as for ``thigh_stroke_share``.
    """
    asset = env.scene[asset_cfg.name]
    qd = asset.data.joint_vel[:, asset_cfg.joint_ids].view(env.num_envs, 4, 3)[..., 2]
    over = torch.clamp(qd.abs() / float(no_load_speed) - float(reserve_frac), min=0.0)
    return torch.sum(torch.square(over), dim=1) * speed_gate(env, command_name, v0, v1)


# --------------------------------------------------------------------------- #
# Events                                                                       #
# --------------------------------------------------------------------------- #
_ROBOT_CFG = SceneEntityCfg("robot")


def payload_com_lanes(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    alpha_range: tuple[float, float],
    t1_range: tuple[float, float],
    t2_range: tuple[float, float],
    t3_range: tuple[float, float],
    t1_range_end: tuple[float, float],
    t2_range_end: tuple[float, float],
    t3_range_end: tuple[float, float],
    zero_frac: float = 0.2,
    robust_frac: float = 0.6,
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> None:
    """Per-episode payload: the previous stage's trunk-COM box on the nominal
    lane, and a box that grows with the severity on the robust lane.

    ``t*_range`` shift the COM of the (payload-scaled) TRUNK. The problem
    statement gives the ROBOT's COM: "could easily vary with at least +-7 cm in
    x & y and +14 cm in z". With the trunk at 7.312 kg x e^{2 alpha} = 17.3 kg
    (alpha 0.4309, +10 kg) in a 32.9 kg robot, a trunk shift ``t`` moves the
    robot's COM by 17.3 / 32.9 = 0.526 t, so the +-7 cm trunk box of the earlier
    stages is only +-3.7 cm of robot COM (+-2.2 cm with no payload). The
    ``*_end`` box (t = 7 cm / 0.526 = 13.3 cm, 14 cm / 0.526 = 26.6 cm up) is the
    PS box read as whole-robot COM at 10 kg; the robust lane interpolates
    ``range + s (range_end - range)``.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    lane = robust_lane(env, robust_frac)[env_ids]
    s = severity(env)
    groups = (
        (env_ids[~lane], t1_range, t2_range, t3_range),
        (env_ids[lane], _lerp(t1_range, t1_range_end, s), _lerp(t2_range, t2_range_end, s),
         _lerp(t3_range, t3_range_end, s)),
    )
    for ids, t1, t2, t3 in groups:
        if ids.numel() > 0:
            pseudo_inertia_with_zero_frac(
                env, ids, alpha_range=alpha_range, t1_range=t1, t2_range=t2, t3_range=t3,
                zero_frac=zero_frac, fixed_zero=False, asset_cfg=asset_cfg,
            )


@requires_model_fields("geom_solref", "geom_friction")
def wheel_rolling_softness(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    timeconst_range: tuple[float, float] = (0.02, 0.04),
    rolling_range: tuple[float, float] = (0.005, 0.02),
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> None:
    """Grass-like ground on the wheel geoms: contact time constant ``solref[0]``
    ~ U(``timeconst_range``) and rolling friction ``friction[2]`` [m] ~
    U(``rolling_range``) (MJCF: 0.02 and 0.01). The wheel geoms carry priority 1,
    so their values are the contact's. Sliding friction is left to
    ``foot_friction``. Ported from rith-run (``wheel_contact_softness``,
    gait_eval on). ``asset_cfg.geom_names``: the wheel collision geoms."""
    from mjlab.envs.mdp.dr._core import _randomize_model_field

    _randomize_model_field(env, env_ids, "geom_solref", entity_type="geom",
                           ranges=timeconst_range, operation="abs", asset_cfg=asset_cfg,
                           axes=[0], default_axes=[0], valid_axes=[0, 1])
    _randomize_model_field(env, env_ids, "geom_friction", entity_type="geom",
                           ranges=rolling_range, operation="abs", asset_cfg=asset_cfg,
                           axes=[2], default_axes=[0], valid_axes=[0, 1, 2])


class lateral_point_push(_apply_body_impulse):
    """The PS push, "a lateral push of 250 N for 0.1 s", at a point on the trunk.

    Per push: a magnitude ~ U(``force_magnitude``); a direction that is LATERAL
    (the robot's +-y, in its yaw frame) with probability ``lateral_frac`` and a
    uniform horizontal heading otherwise; and an application point
    ``r = (x, 0, z)`` in the base frame, x ~ U(+-``lever_x``), z ~ U(``lever_z``).
    The wrench written is the force plus the torque ``r x F`` about the base
    COM, so a push ahead of or behind the COM also yaws the robot and one above
    it rolls it. The PS fixes the direction, size and duration but not the
    point, and a push off the COM is what knocks the heading at speed.

    Nominal lane: the previous stage's push (at the COM, scaled by
    ``1 - push_relax * g`` at running commands, ``g`` = :func:`speed_gate`).
    Robust lane: the lever arm is scaled by the severity ``s`` and the relax by
    ``1 - s``, so at ``s = 1`` it takes the full PS push at any speed, anywhere
    in the lever box. Use with ``mode="step"``.

    The lever torque is kept on ``env._xt_push_torque`` and written by
    :class:`yaw_moment_with_push`, which must replace ``constant_yaw_moment``:
    that event rewrites the torque part of the base wrench every step and
    would otherwise erase it.
    """

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        force_magnitude: tuple[float, float],
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
        asset_cfg: SceneEntityCfg,
        command_name: str = "twist",
        lateral_frac: float = 0.7,
        lever_x: float = 0.20,
        lever_z: tuple[float, float] = (-0.05, 0.15),
        push_relax: float = 0.5,
        robust_frac: float = 0.6,
        v0: float = 3.2,
        v1: float = 4.2,
    ) -> None:
        del env_ids, asset_cfg, cooldown_s  # cooldown is captured at init
        dt = self._step_dt
        if getattr(env, "_xt_push_torque", None) is None:
            env._xt_push_torque = torch.zeros((env.num_envs, 3), device=self._device)
        self._time_remaining[self._active] -= dt
        expired = self._active & (self._time_remaining <= 0)
        if expired.any():
            ids = expired.nonzero(as_tuple=False).squeeze(-1)
            zeros = torch.zeros((len(ids), self._num_bodies, 3), device=self._device)
            self._asset.write_external_wrench_to_sim(zeros, zeros, env_ids=ids, body_ids=self._body_ids)
            env._xt_push_torque[ids] = 0.0
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
            self._interval_time_left[ids] = self._sample_cooldown(len(ids))

        self._interval_time_left -= dt
        eligible = (~self._active) & (self._interval_time_left <= 0)
        if not eligible.any():
            return
        ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)
        dev = self._device
        lane = robust_lane(env, robust_frac)[ids].to(torch.float32)
        s = severity(env)

        lo, hi = force_magnitude
        mag = lo + torch.rand(n, device=dev) * (hi - lo)
        g = speed_gate(env, command_name, v0, v1)[ids]
        mag = mag * (1.0 - float(push_relax) * (1.0 - s * lane) * g)

        quat = self._asset.data.root_link_quat_w[ids]                    # (w, x, y, z)
        w, x, y, z = quat.unbind(dim=-1)
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        side = torch.where(torch.rand(n, device=dev) < 0.5, -0.5 * math.pi, 0.5 * math.pi)
        heading_b = torch.where(torch.rand(n, device=dev) < float(lateral_frac), side,
                                torch.rand(n, device=dev) * (2.0 * math.pi))
        heading_w = heading_b + yaw
        force = torch.stack((mag * torch.cos(heading_w), mag * torch.sin(heading_w),
                             torch.zeros(n, device=dev)), dim=-1)

        scale = s * lane
        rx = (2.0 * torch.rand(n, device=dev) - 1.0) * float(lever_x) * scale
        rz = (lever_z[0] + torch.rand(n, device=dev) * (lever_z[1] - lever_z[0])) * scale
        r_w = torch.stack((rx * torch.cos(yaw), rx * torch.sin(yaw), rz), dim=-1)
        torque = torch.linalg.cross(r_w, force, dim=-1)

        forces = force.unsqueeze(1).expand(n, self._num_bodies, 3).contiguous()
        torques = torque.unsqueeze(1).expand(n, self._num_bodies, 3).contiguous()
        self._asset.write_external_wrench_to_sim(forces, torques, env_ids=ids, body_ids=self._body_ids)
        env._xt_push_torque[ids] = torque
        d_lo, d_hi = duration_s
        self._time_remaining[ids] = d_lo + torch.rand(n, device=dev) * (d_hi - d_lo)
        self._active[ids] = True
        self._interval_time_left[ids] = self._sample_cooldown(n)


class yaw_moment_with_push(constant_yaw_moment):
    """:class:`.domain_randomization.constant_yaw_moment` that also carries the
    lever torque of an active :class:`lateral_point_push`.

    ``constant_yaw_moment`` rewrites the torque part of the base wrench every
    step (so an expiring push does not switch the yaw moment off). Here the
    torque written is the episode's constant yaw moment plus
    ``env._xt_push_torque``, which the push sets while it is active and clears
    when it ends. Same parameters; use with ``mode="step"`` after the push.
    """

    def __call__(self, env, env_ids, torque_range, zero_frac, asset_cfg) -> None:
        del env_ids, asset_cfg
        fresh = env.episode_length_buf <= 1
        if fresh.any():
            n = int(fresh.sum())
            lo, hi = torque_range
            tz = lo + torch.rand(n, device=self._tz.device) * (hi - lo)
            tz *= (torch.rand(n, device=self._tz.device) >= zero_frac).float()
            self._tz[fresh] = tz
        torques = torch.zeros((env.num_envs, self._num_bodies, 3), device=self._tz.device)
        torques[:, :, 2] = self._tz.unsqueeze(1)
        extra = getattr(env, "_xt_push_torque", None)
        if extra is not None:
            torques = torques + extra.unsqueeze(1)
        self._asset.write_external_wrench_to_sim(None, torques, body_ids=self._body_ids)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Curricula                                                                    #
# --------------------------------------------------------------------------- #
def _column_state(env: "ManagerBasedRlEnv", n_cols: int) -> dict[str, torch.Tensor]:
    st = getattr(env, "_xt_col", None)
    if st is None or st["eps"].numel() != n_cols:
        st = {
            "eps": torch.zeros(n_cols, device=env.device),
            "falls": torch.zeros(n_cols, device=env.device),
            "rate": torch.full((n_cols,), float("nan"), device=env.device),
        }
        env._xt_col = st
    return st


def terrain_levels_fall_gated(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    promote_ratio: float = 0.8,
    demote_ratio: float = 0.4,
    min_expected_m: float = 4.0,
    promote_ratio_by_terrain: dict[str, float] | None = None,
    max_fall_up: float = 0.15,
    min_episodes: int = 150,
    ungated: tuple[str, ...] = ("flat",),
) -> dict[str, torch.Tensor]:
    """:func:`.curriculums.terrain_levels_tracking` whose PROMOTIONS on a column
    are also gated on that column's recent fall share.

    ``terrain_levels_tracking`` promotes each episode on its own result (covered
    >= ``promote_ratio`` of the commanded displacement without falling) and
    demotes on a fall. That drives every column to the row where enough episodes
    still pass, which measured as 25-35 % falls on the obstacle columns
    (stability, stability2, stability3). Here the per-episode rule is unchanged
    but a column only promotes while its fall share over the last
    ``min_episodes`` finished episodes is <= ``max_fall_up``, so each column
    settles at the hardest row it crosses reliably instead of the hardest row it
    sometimes survives. Demotions are not gated.

    The windowed fall shares are kept on ``env._xt_col`` and shared with
    :func:`column_speed_caps_gated`. Columns in ``ungated`` (flat: its "level"
    is not a difficulty, and its falls come from the speed frontier) are never
    gated. A fall is any non-time-out termination (self-contact included).
    """
    terrain = env.scene.terrain
    assert terrain is not None
    term = env.command_manager.get_term(command_name)
    robot = env.scene["robot"]
    gen = terrain.cfg.terrain_generator
    names = list(gen.sub_terrains.keys())
    types = terrain.terrain_types
    st = _column_state(env, len(names))

    actual = robot.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
    expected = torch.stack(
        (term.metrics["expected_net_dx"][env_ids], term.metrics["expected_net_dy"][env_ids]), dim=1)
    exp_norm = torch.norm(expected, dim=1)
    progress = (actual * expected).sum(dim=1) / exp_norm.clamp(min=1e-6)
    ratio = progress / exp_norm.clamp(min=1e-6)
    fell = env.termination_manager.terminated[env_ids]
    tested = exp_norm >= min_expected_m
    cols = types[env_ids].long()

    up_bar = torch.full_like(ratio, float(promote_ratio))
    for name, r in (promote_ratio_by_terrain or {}).items():
        if name in names:
            up_bar = torch.where(cols == names.index(name), torch.full_like(ratio, float(r)), up_bar)

    first = env.common_step_counter == 0  # spawn poses, not runs
    if not first and env_ids.numel() > 0:
        st["eps"] += torch.bincount(cols, minlength=len(names)).float()
        st["falls"] += torch.bincount(cols, weights=fell.float(), minlength=len(names))
        full = st["eps"] >= float(min_episodes)
        if bool(full.any()):
            st["rate"] = torch.where(full, st["falls"] / st["eps"].clamp(min=1.0), st["rate"])
            st["eps"] = torch.where(full, torch.zeros_like(st["eps"]), st["eps"])
            st["falls"] = torch.where(full, torch.zeros_like(st["falls"]), st["falls"])

    gate = torch.isnan(st["rate"]) | (st["rate"] <= float(max_fall_up))
    for name in ungated:
        if name in names:
            gate[names.index(name)] = True

    move_up = ~fell & tested & (ratio >= up_bar) & gate[cols]
    move_down = fell | (tested & (ratio < demote_ratio))
    if first:
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)
    terrain.update_env_origins(env_ids, move_up, move_down)

    levels = terrain.terrain_levels.float()
    n = max(int(env_ids.numel()), 1)
    out = {
        "mean": levels.mean(),
        "max": levels.max(),
        "promoted_frac": move_up.float().sum() / n,
        "demoted_frac": move_down.float().sum() / n,
    }
    for i, name in enumerate(names):
        m = cols == i
        if bool(m.any()):
            out[f"fall_frac/{name}"] = fell[m].float().mean()
        if not bool(torch.isnan(st["rate"][i])):
            out[f"fall_rate/{name}"] = st["rate"][i]
        out[f"gate/{name}"] = gate[i].float()
    return out


def column_speed_caps_gated(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    columns: dict[str, tuple[float, float, float]],
    step: float = 0.25,
    max_fall_up: float = 0.10,
    min_fall_down: float = 0.25,
    floor_below_start: float = 1.0,
    cooldown_steps: int = 2400,
) -> dict[str, torch.Tensor]:
    """Per-column ``||cmd_xy||`` caps that follow each column's own fall share.

    ``columns``: ``{name: (cap_start, cap_max, level_up)}``. Once per
    ``cooldown_steps`` env steps and per column, with ``rate`` the windowed fall
    share from :func:`terrain_levels_fall_gated` and ``level`` the column's mean
    terrain level:

        raise by ``step`` (to ``cap_max``)  if rate <= ``max_fall_up`` and level >= ``level_up``
        lower by ``step``                    if rate >  ``min_fall_down``

    (never below ``cap_start - floor_below_start``). Speed and terrain level are
    separate knobs on the same column: the level gate (fall share <= 0.15) lets
    the rows rise first, and the speed only rises on rows the robot already
    holds with a lower fall share. stability3 raised the obstacle cap on the
    terrain level alone and the level lagged the falls: the cap went 3.0 -> 4.5
    in 500 iterations while block / curb falls went to 31-45 %.

    The caps are written into the twist term's cap table, so the columns must
    already have an entry in ``terrain_speed_caps``.
    """
    del env_ids
    term = env.command_manager.get_term(command_name)
    terrain = getattr(env.scene, "terrain", None)
    table = term._terrain_cap_table() if term is not None else None
    gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if table is None or gen is None or getattr(terrain, "terrain_types", None) is None:
        return {}
    names = list(gen.sub_terrains.keys())
    st = _column_state(env, len(names))
    caps = getattr(env, "_xt_col_caps", None)
    if caps is None:
        caps = {n: [float(v[0]), int(env.common_step_counter)] for n, v in columns.items() if n in names}
        env._xt_col_caps = caps

    types = terrain.terrain_types
    levels = terrain.terrain_levels.float()
    out: dict[str, torch.Tensor] = {}
    for name, (cap_start, cap_max, level_up) in columns.items():
        if name not in caps:
            continue
        c = names.index(name)
        m = types == c
        level = float(levels[m].mean()) if bool(m.any()) else 0.0
        rate = float(st["rate"][c])
        cap, last = caps[name]
        if not math.isnan(rate) and env.common_step_counter - last >= cooldown_steps:
            new = cap
            if rate <= max_fall_up and level >= level_up:
                new = min(cap + step, float(cap_max))
            elif rate > min_fall_down:
                new = max(cap - step, float(cap_start) - float(floor_below_start))
            if new != cap:
                caps[name] = [new, int(env.common_step_counter)]
                cap = new
        table[c, 0] = cap
        out[f"cap/{name}"] = torch.tensor(cap)
        out[f"level/{name}"] = torch.tensor(level)
    return out


def robust_severity(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    robust_frac: float = 0.6,
    step: float = 0.1,
    max_excess_up: float = 0.05,
    min_excess_down: float = 0.15,
    min_episodes: int = 300,
    cooldown_steps: int = 2400,
    start: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Robust-lane severity ``s`` in [0, 1], gated on what the hardening costs.

    Both lanes run the same commands, terrain and curricula; only the
    disturbances differ. So ``excess = fall share(robust lane) - fall share
    (nominal lane)`` over the same window is the cost of the hardening alone,
    whatever the speed and terrain frontiers are doing to the absolute level.
    Once both lanes have ``min_episodes`` finished episodes and
    ``cooldown_steps`` have passed:

        s += step  if excess <= ``max_excess_up``
        s -= step  if excess >  ``min_excess_down``

    The severity is read by ``payload_com_lanes`` and ``lateral_point_push``.
    """
    if not hasattr(env, "_xt_robust_sev"):
        env._xt_robust_sev = float(start)
        env._xt_robust_cnt = [0.0, 0.0, 0.0, 0.0]  # eps_r, falls_r, eps_n, falls_n
        env._xt_robust_last = int(env.common_step_counter)
        env._xt_robust_rates = (float("nan"), float("nan"))
    if env.common_step_counter > 0 and env_ids.numel() > 0:
        lane = robust_lane(env, robust_frac)[env_ids]
        fell = env.termination_manager.terminated[env_ids].float()
        sums = torch.stack((lane.float().sum(), (fell * lane).sum(),
                            (~lane).float().sum(), (fell * (~lane)).sum())).tolist()
        env._xt_robust_cnt = [a + b for a, b in zip(env._xt_robust_cnt, sums)]
    er, fr, en, fn = env._xt_robust_cnt
    if (er >= min_episodes and en >= min_episodes
            and env.common_step_counter - env._xt_robust_last >= cooldown_steps):
        rate_r, rate_n = fr / er, fn / en
        excess = rate_r - rate_n
        s = env._xt_robust_sev
        if excess <= max_excess_up:
            s = min(s + step, 1.0)
        elif excess > min_excess_down:
            s = max(s - step, 0.0)
        env._xt_robust_sev = round(s, 6)
        env._xt_robust_cnt = [0.0, 0.0, 0.0, 0.0]
        env._xt_robust_last = int(env.common_step_counter)
        env._xt_robust_rates = (rate_r, rate_n)
    rate_r, rate_n = env._xt_robust_rates
    out = {"severity": torch.tensor(env._xt_robust_sev)}
    if not math.isnan(rate_r):
        out["fall_robust"] = torch.tensor(rate_r)
        out["fall_nominal"] = torch.tensor(rate_n)
        out["excess"] = torch.tensor(rate_r - rate_n)
    return out
