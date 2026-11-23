"""Hardware-ready line: stance, safety and tracking terms ported from teammates' branches.

Each block names the branch it came from (code as of 22 Nov 2026, local refs).
Only small edits, marked in the docstrings. Use them from env configs as
``mdp.<name>``; they are re-exported by ``mdp/__init__.py``.

- Deva (``deva-split-arch``): ``wheel_contact_slip``, ``wheel_stall``,
  ``axle_under_hip``, ``axle_track_width``; the legs'-share ``gate_on`` of
  :func:`.rewards.speed_gate` is merged into ``rewards.py``.
- Arpit (``Arpit_MoE``): ``track_bias_avg``, ``dc_torque_use``,
  ``leg_torque_soft_limit``, ``joint_speed_over_no_load``, ``leg_pair_clearance``.

New on hw-clean (bottom of the file): the flight budget by speed band, the
terrain-independent body-rise cap and the low-speed rolling term of the hardware-ready line.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from .rewards import speed_gate

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = [
    "wheel_contact_slip", "wheel_stall", "axle_under_hip", "axle_track_width",
    "track_bias_avg", "dc_torque_use", "leg_torque_soft_limit", "joint_speed_over_no_load",
    "leg_pair_clearance",
    "robot_airborne_time", "flight_budget_excess", "body_rise_excess", "low_speed_airborne_wheels",
]

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


# ---------------------------------------------------------------------------
# Deva (deva-split-arch)
# ---------------------------------------------------------------------------

def wheel_contact_slip(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    wheel_body_cfg: SceneEntityCfg,
    wheel_radius: float = 0.086,
    contact_force: float = 10.0,
    max_slip: float = 5.0,
    load_ref: float | None = None,
    dead_zone: float = 0.0,
) -> torch.Tensor:
    """Sliding speed of the wheels' contact points [m/s], summed over the
    wheels in contact: the horizontal part of

        v_contact = v_axle + omega_wheel x (-R z_world)

    with v_axle the axle site's world velocity and omega_wheel the wheel
    BODY's world angular velocity. Instantaneous each policy step; a wheel is
    in contact if its force exceeded ``contact_force`` at any substep of the
    sensor history. Site and body orders must match (FL, FR, RL, RR); each
    wheel's contribution is clamped at ``max_slip``.

    Unlike :func:`wheel_slip` (joint speed omega R only), the body's world
    angular velocity includes the calf's pitch: a locked wheel still rolls on
    its rim as the calf rotates through stance, so its axle moves while the
    contact point stays put. Correct for locked and rolling wheels alike. The
    contact point is taken straight below the axle (exact on flat ground).

    ``dead_zone`` [m/s] is subtracted from each wheel's slip first (the
    straight-below contact point is slightly off on bumps and edges).
    ``load_ref`` [N] (None = off) weights each wheel by ``clamp(F / load_ref,
    0, 1)``, F its contact force averaged over the sensor history, instead of
    counting it in full: a wheel carrying its share of the body (~110 N per
    stance wheel of the nominal robot in a trot) counts fully, a touchdown or
    lift-off grazing at 10-50 N, whose grip mu F moves almost nothing, counts
    in proportion. Clamped, so payload does not scale the penalty.
    Use with a negative weight."""
    asset: Entity = env.scene[site_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    assert fh is not None
    f_norm = torch.norm(fh, dim=-1)  # [B, W, H]
    in_contact = torch.max(f_norm, dim=-1)[0] > contact_force  # [B, W]
    weight = in_contact.float()
    if load_ref is not None:
        weight = weight * torch.clamp(f_norm.mean(dim=-1) / float(load_ref), 0.0, 1.0)
    v = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :]  # [B, W, 3]
    w = asset.data.body_link_ang_vel_w[:, wheel_body_cfg.body_ids, :]  # [B, W, 3]
    # omega x (0, 0, -R) = (-R w_y, R w_x, 0)
    vx = v[..., 0] - wheel_radius * w[..., 1]
    vy = v[..., 1] + wheel_radius * w[..., 0]
    slip = torch.clamp(torch.sqrt(vx * vx + vy * vy) - dead_zone, min=0.0, max=max_slip)
    return torch.sum(slip * weight, dim=1)


def _wheel_stall_state(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    command_name: str,
    contact_force: float = 10.0,
    min_cmd: float = 0.3,
    min_ratio: float = 0.3,
    min_stall_s: float = 0.1,
    window_s: float = 0.5,
    settle_s: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-wheel stall state ``(stalled, from_stall)``, both ``[B, W]`` bool,
    updated once per env step (cached on the env, so every term that asks
    in the same step gets the same answer).

    A wheel is stalled once, for ``min_stall_s`` s in a row, it is grounded
    (force above ``contact_force`` N at a substep of the sensor history), the
    command has |vx| > ``min_cmd`` m/s and was set ``settle_s`` s ago or more
    (an accelerating robot is not stalled), and its axle moves along the
    commanded direction at under ``min_ratio`` x |vx| (axle site velocity,
    world, on the base's horizontal heading). A wheel blocked by an obstacle
    edge stops there; so do all four spinning on ice.

    ``from_stall`` marks, for the step a wheel lands, a swing that lifted off
    within ``window_s`` s of the wheel's last stall: what
    :func:`wheel_air_time` and :func:`swing_clearance` pay in full with their
    ``stall_cfg``. Site order must match the sensor's (FL, FR, RL, RR)."""
    from mjlab.utils.lab_api.math import quat_apply

    step = int(env.common_step_counter)
    cache = getattr(env, "_xt_stall", None)
    if cache is not None and cache["step"] == step:
        return cache["stalled"], cache["from_stall"]

    # The reward manager resolves only top-level SceneEntityCfg params; one
    # nested in a swing term's ``stall_cfg`` arrives unresolved (all sites).
    if isinstance(site_cfg.site_ids, slice):
        site_cfg.resolve(env.scene)
    asset: Entity = env.scene[site_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    air = sensor.data.current_air_time
    assert fh is not None and air is not None
    grounded =torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > contact_force  # [B, W]
    B, W = grounded.shape
    dt = env.step_dt

    term = env.command_manager.get_term(command_name)
    vx_cmd = env.command_manager.get_command(command_name)[:, 0]
    settled = term.time_since_resample >= settle_s
    moving = (vx_cmd.abs() > min_cmd) & settled  # [B]

    fwd = quat_apply(asset.data.root_link_quat_w, torch.tensor([1.0, 0.0, 0.0], device=vx_cmd.device).expand(B, 3))
    fwd = fwd[:, :2] / torch.clamp(torch.norm(fwd[:, :2], dim=1, keepdim=True), min=1e-6)
    v_axle = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :2]  # [B, W, 2]
    v_fwd = torch.sum(v_axle * fwd.unsqueeze(1), dim=-1) * torch.sign(vx_cmd).unsqueeze(1)
    stuck = grounded & moving.unsqueeze(1) & (v_fwd < min_ratio * vx_cmd.abs().unsqueeze(1))

    if cache is None or cache["stall_time"].shape != (B, W):
        cache = {
            "stall_time": torch.zeros(B, W, device=grounded.device),
            "since_stall": torch.full((B, W), 1.0e6, device=grounded.device),
            "lifted_from_stall": torch.zeros(B, W, dtype=torch.bool, device=grounded.device),
        }
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    stall_time = torch.where(stuck & ~fresh, cache["stall_time"] + dt, 0.0)
    stalled = stall_time >= min_stall_s - 1.0e-6  # float sums of dt
    since_stall = torch.where(fresh, 1.0e6, torch.where(stalled, 0.0, cache["since_stall"] + dt))
    # Touchdowns this step are judged on the flag their swing carried.
    from_stall = cache["lifted_from_stall"] & ~fresh
    swinging = air > 0.0
    lifted = swinging & ~fresh & (cache["lifted_from_stall"] | (since_stall < window_s))

    env._xt_stall = {
        "step": step,
        "stall_time": stall_time,
        "since_stall": since_stall,
        "lifted_from_stall": lifted,
        "stalled": stalled,
        "from_stall": from_stall,
    }
    return stalled, from_stall


def wheel_stall(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    command_name: str,
    contact_force: float = 10.0,
    min_cmd: float = 0.3,
    min_ratio: float = 0.3,
    min_stall_s: float = 0.1,
    window_s: float = 0.5,
    settle_s: float = 1.0,
) -> torch.Tensor:
    """Number of stalled wheels (:func:`_wheel_stall_state`), so the weight
    is per wheel per second stuck. Use with a negative weight: lifting the
    stuck wheel (paid by the swing terms' ``stall_cfg``) is the cheap way out."""
    stalled, _ = _wheel_stall_state(
        env, sensor_name, site_cfg, command_name, contact_force, min_cmd, min_ratio, min_stall_s, window_s, settle_s
    )
    return stalled.float().sum(dim=1)


def axle_under_hip(
    env: "ManagerBasedRlEnv",
    site_cfg: SceneEntityCfg,
    nominal_x: tuple[float, ...],
    band: float = 0.04,
    tau: float = 0.4,
) -> torch.Tensor:
    """Wheels kept under their hips on average: sum over legs of
    ``clamp(|mean_x - nominal_x| - band, 0)`` [m]. ``mean_x`` is an
    exponential moving average (time constant ``tau`` s, 2-3 strides) of the
    axle site's x in the base frame, kept on the env and reset to
    ``nominal_x`` (its default-pose value, FL FR RL RR) on episode reset.

    Averaged, not instantaneous: a stance leg sweeping 1.3 m/s against the
    body moves its wheel 13-20 cm per stance, so any band on the instant
    position taxes the stroke itself (the fourth Phase 3 run, +-6 cm on the
    instant x, dropped the stroke for it). A stroke symmetric about the hip
    averages out and is free; a stance that drifts (front legs tucked in,
    rear legs swept back) pays linearly. Use with a negative weight. Not
    speed-gated."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[site_cfg.name]
    rel_w = asset.data.site_pos_w[:, site_cfg.site_ids, :] - asset.data.root_link_pos_w.unsqueeze(1)
    B, W, _ = rel_w.shape
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(B, W, 4)
    x = quat_apply_inverse(quat.reshape(-1, 4), rel_w.reshape(-1, 3)).view(B, W, 3)[..., 0]
    nominal = torch.tensor(nominal_x, device=x.device, dtype=x.dtype).expand(B, W)

    mean_x = getattr(env, "_xt_axle_x_mean", None)
    if mean_x is None or mean_x.shape != x.shape:
        mean_x = nominal.clone()
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    mean_x = torch.where(fresh, nominal, mean_x)
    alpha = min(env.step_dt / tau, 1.0)
    mean_x = mean_x + alpha * (x - mean_x)
    env._xt_axle_x_mean = mean_x
    drift = torch.clamp(torch.abs(mean_x - nominal) - band, min=0.0)
    return drift.sum(dim=1)


def axle_track_width(
    env: "ManagerBasedRlEnv",
    site_cfg: SceneEntityCfg,
    nominal_width: tuple[float, float],
    band: float = 0.03,
    tau: float = 0.4,
) -> torch.Tensor:
    """Front and rear track widths held at nominal on average: sum over the
    two pairs of ``clamp(|mean_w - nominal_w| - band, 0)`` [m], with
    ``w = y_left - y_right`` of the axle sites in the base frame. ``site_cfg``
    lists the axles FL, FR, RL, RR; ``nominal_width`` is (front, rear) at the
    default pose. ``mean_w`` is an exponential moving average (time constant
    ``tau`` s), kept on the env and reset to nominal on episode reset, as in
    :func:`axle_under_hip`.

    Charges narrowing (legs drawn in toward the centreline) and splaying
    alike. Free: both feet of a pair shifting the same way (leaning over a
    payload's COM, into a turn), since the width does not change; and
    lateral steps, turns and push catches, which swing a foot out and back
    within the average and the band. Use with a negative weight. Not gated."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[site_cfg.name]
    rel_w = asset.data.site_pos_w[:, site_cfg.site_ids, :] - asset.data.root_link_pos_w.unsqueeze(1)
    B, W, _ = rel_w.shape
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(B, W, 4)
    y = quat_apply_inverse(quat.reshape(-1, 4), rel_w.reshape(-1, 3)).view(B, W, 3)[..., 1]
    width = torch.stack([y[:, 0] - y[:, 1], y[:, 2] - y[:, 3]], dim=1)
    nominal = torch.tensor(nominal_width, device=y.device, dtype=y.dtype).expand(B, 2)

    mean_w = getattr(env, "_xt_track_width_mean", None)
    if mean_w is None or mean_w.shape != width.shape:
        mean_w = nominal.clone()
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    mean_w = torch.where(fresh, nominal, mean_w)
    alpha = min(env.step_dt / tau, 1.0)
    mean_w = mean_w + alpha * (width - mean_w)
    env._xt_track_width_mean = mean_w
    drift = torch.clamp(torch.abs(mean_w - nominal) - band, min=0.0)
    return drift.sum(dim=1)


# ---------------------------------------------------------------------------
# Arpit (Arpit_MoE)
# ---------------------------------------------------------------------------

def _terrain_mask(env: "ManagerBasedRlEnv", names: tuple[str, ...]) -> torch.Tensor:
    """``[B]`` bool: env is on one of the ``names`` sub-terrain columns. All
    False without a curriculum terrain or with no names."""
    terrain = getattr(env.scene, "terrain", None)
    gen = getattr(getattr(env.cfg.scene, "terrain", None), "terrain_generator", None)
    out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if not names or terrain is None or gen is None or not gen.curriculum             or getattr(terrain, "terrain_types", None) is None:
        return out
    all_names = list(gen.sub_terrains.keys())
    unknown = set(names) - set(all_names)
    if unknown:
        raise ValueError(f"terrain names {sorted(unknown)} not in sub_terrains {all_names}")
    types = terrain.terrain_types.long()
    for n in names:
        out |= types == all_names.index(n)
    return out


def track_bias_avg(
    env: "ManagerBasedRlEnv",
    command_name: str,
    axis: str,
    tau_s: float = 1.0,
    dead_zone: float = 0.02,
    warmup_s: float = 1.0,
) -> torch.Tensor:
    """Persistent yaw-rate (``axis="yaw"``, body wz, rad/s) or lateral
    (``axis="y"``, body vy, m/s) tracking offset: an exponential mean (time
    constant ``tau_s``) of ``v - cmd``, ``relu(|mean| - dead_zone)``, once
    ``warmup_s`` has passed since the last twist resample; use a negative
    weight. Every env and command, heading envs included.

    model_25699 (SprintTrotStableRelax) in the training env, straight command,
    flat, no pushes, mean policy: wz +0.106 / +0.066 / +0.028 rad/s and vy
    -0.08 / -0.14 / -0.17 m/s at 3 / 4 / 5 m/s (model_21999: |wz|, |vy| <=
    0.02); the same in sim2sim, where a 3 m/s run turns 76 deg in 12 s. A
    constant offset of that size is nearly free for the per-step terms: the
    yaw and lateral barriers start at 0.3 rad/s and 0.2 m/s; the exp kernels'
    std grows with the command, and most commands are not straight; in heading
    envs the heading controller commands the offset away. Averaged over ~1 s
    the trot's per-stride yaw and sway cancel, so only the offset is charged.
    State: ``env._xt_track_bias_ema[axis]`` [B], restarted at every resample
    and episode start."""
    asset: Entity = env.scene["robot"]
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    if axis == "y":
        e = asset.data.root_link_lin_vel_b[:, 1] - cmd[:, 1]
    elif axis == "yaw":
        e = asset.data.root_link_ang_vel_b[:, 2] - cmd[:, 2]
    else:
        raise ValueError(f"axis must be 'y' or 'yaw', got {axis!r}")
    store = getattr(env, "_xt_track_bias_ema", None)
    if store is None:
        store = env._xt_track_bias_ema = {}
    ema = store.get(axis)
    if ema is None or ema.shape != e.shape:
        ema = e.clone()
    since = getattr(term, "time_since_resample", None)
    fresh = env.episode_length_buf <= 1
    if since is not None:
        fresh = fresh | (since <= env.step_dt * 0.5)
    alpha = min(env.step_dt / max(tau_s, 1e-6), 1.0)
    ema = torch.where(fresh, e, ema + alpha * (e - ema))
    store[axis] = ema
    active = since >= warmup_s if since is not None else torch.ones_like(fresh)
    return torch.clamp(ema.abs() - dead_zone, min=0.0) * active.float()


def dc_torque_use(env: "ManagerBasedRlEnv", asset: Entity, joint_ids) -> torch.Tensor:
    """``[B, J]`` torque use in [0, 1]: ``|tau|`` over the torque the DcMotor can
    give at the current joint speed in the direction of ``tau``
    (``min(sat (1 - sign(tau) dq / v_nl), effort)``, mjlab's DcMotorActuator
    curve, the law of ``scripts/_actuator.py``). 1 = on the curve (saturated)."""
    key = tuple(joint_ids) if not isinstance(joint_ids, slice) else "all"
    cache = getattr(env, "_xt_dc_curve", None)
    if cache is None or cache[0] != key:
        n = asset.data.qfrc_actuator.shape[1]
        vnl = torch.full((n,), float("inf"), device=env.device)
        eff = torch.ones(n, device=env.device)
        sat = torch.ones(n, device=env.device)
        for a in asset.actuators:
            for jid in a.target_ids:
                vnl[jid] = float(a.cfg.velocity_limit)
                eff[jid] = float(a.cfg.effort_limit)
                sat[jid] = float(getattr(a.cfg, "saturation_effort", None) or a.cfg.effort_limit)
        idx = torch.arange(n, device=env.device) if key == "all" else torch.as_tensor(joint_ids, device=env.device)
        cache = env._xt_dc_curve = (key, vnl[idx], eff[idx], sat[idx])
    _, vnl, eff, sat = cache
    tau = asset.data.qfrc_actuator[:, joint_ids]
    dq = asset.data.joint_vel[:, joint_ids]
    # along the motion the back-EMF takes torque away; against it the curve
    # gives more, capped at the effort limit
    along = torch.sign(tau) * dq
    avail = torch.minimum(sat * (1.0 - along / vnl), eff).clamp(min=1e-3)
    return torch.clamp(tau.abs() / avail, max=1.0)


def leg_torque_soft_limit(
    env: "ManagerBasedRlEnv",
    soft_limit: float = 0.9,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str | None = None,
    relax_soft_limit: float | None = None,
    relax_v0: float = 5.0,
    relax_v1: float = 5.5,
    relax_terrains: tuple[str, ...] = (),
) -> torch.Tensor:
    """Torque use above ``soft_limit`` of the DcMotor curve
    (:func:`dc_torque_use`), as ``mean over joints of (relu(use - soft) /
    (1 - soft))^2`` in [0, 1]: 0 up to 90 % use, 1 when every joint is
    saturated.

    legged_gym's ``torque_limits`` (Rudin et al. 2022) charges
    ``relu(|tau| - soft_torque_limit * limit)``; here the limit is the
    speed-dependent one the motor actually has, so the 10 % headroom is kept
    at speed too, where the static effort limit is never reached. Penalises
    only: the stride terms set how hard the legs work and this caps it.

    ``relax_soft_limit`` (None = off, needs ``command_name``): on envs of the
    ``relax_terrains`` columns the limit moves from ``soft_limit`` to
    ``relax_soft_limit`` as the commanded |vx| goes from ``relax_v0`` to
    ``relax_v1`` (:func:`speed_gate`). Past ~6 m/s the stance calf has to run on
    its torque-speed curve at the ends of the stroke, so a 90 % cap there
    charges the gait the top speed needs; the rest of the fleet keeps the
    headroom. Without a curriculum terrain (play) no env is relaxed."""
    asset: Entity = env.scene[asset_cfg.name]
    use = dc_torque_use(env, asset, asset_cfg.joint_ids)
    soft = torch.full((use.shape[0], 1), float(soft_limit), device=use.device)
    if relax_soft_limit is not None:
        if command_name is None:
            raise ValueError("leg_torque_soft_limit: relax_soft_limit needs command_name")
        gate = speed_gate(env, command_name, relax_v0, relax_v1) * _terrain_mask(env, relax_terrains).float()
        soft = soft + (float(relax_soft_limit) - float(soft_limit)) * gate.unsqueeze(1)
    over = torch.clamp(use - soft, min=0.0) / torch.clamp(1.0 - soft, min=1e-6)
    return torch.square(over).mean(dim=1)


def joint_speed_over_no_load(
    env: "ManagerBasedRlEnv",
    scale: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Joint speed past the motor's no-load speed, ``sum over joints of
    (relu(|dq| / v_nl - 1) / scale)^2``, with ``v_nl`` each joint's actuator
    ``velocity_limit``. Use a negative weight.

    Unlike :func:`calf_speed_soft_limit` (85 % soft limit, which slowed the
    stride in LegClearRobustCalf) this charges only speeds the motor cannot
    reach under its own power: the joint is being back-driven. The sim2sim
    evaluator FAILs model_35900 on it (rear calf 107-108 % of 9.52 rad/s), and
    the training sim shows the same (rear calf peak 1.22, > 1.0 on 5-6 % of
    steps at 6 m/s; rear wheel peak 1.12, 1.5-2 % of steps;
    ``hw_margin_probe.py``)."""
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    key = tuple(jids) if not isinstance(jids, slice) else "all"
    cache = env.__dict__.setdefault("_xt_vnl", {})  # one entry per joint set (calf and wheel terms)
    if key not in cache:
        n = asset.data.joint_vel.shape[1]
        vnl = torch.full((n,), float("inf"), device=env.device)
        for a in asset.actuators:
            for jid in a.target_ids:
                vnl[jid] = float(a.cfg.velocity_limit)
        idx = torch.arange(n, device=env.device) if key == "all" else torch.as_tensor(jids, device=env.device)
        cache[key] = vnl[idx]
    frac = asset.data.joint_vel[:, jids].abs() / cache[key]
    over = torch.clamp(frac - 1.0, min=0.0) / float(scale)
    return torch.square(over).sum(dim=1)


def leg_pair_clearance(
    env: "ManagerBasedRlEnv",
    site_cfg: SceneEntityCfg,
    pairs: tuple[tuple[int, int], ...],
    min_gap: float,
    scale: float = 0.05,
    axis: str = "y",
) -> torch.Tensor:
    """Lateral axle-to-axle distance of left/right leg pairs in the base frame
    (``pairs`` index ``site_cfg``'s sites, left first): ``sum ((min_gap - gap)
    / scale)^2`` over pairs closer than ``min_gap`` [m]. A margin before the
    legs touch, since MuJoCo CPU (the evaluator) collides more often than the
    training sim. Use a negative weight.

    ``axis="x"`` measures front-to-rear instead (pairs front first, e.g.
    FL-RL and FR-RR): front and rear wheels of one side share a plane, so
    a long stroke can bring the tyres together (gap 0.172 m = 2 R).
    Generalised on hw-clean; Arpit's original is the ``"y"`` case."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[site_cfg.name]
    p = asset.data.site_pos_w[:, site_cfg.site_ids, :] - asset.data.root_link_pos_w.unsqueeze(1)
    B, W, _ = p.shape
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(B, W, 4)
    y = quat_apply_inverse(quat.reshape(-1, 4), p.reshape(-1, 3)).view(B, W, 3)[..., 0 if axis == "x" else 1]
    total = torch.zeros(B, device=y.device)
    for left, right in pairs:
        gap = y[:, left] - y[:, right]
        total += torch.square(torch.clamp(min_gap - gap, min=0.0) / scale)
    return total


# --------------------------------------------------------------------------- #
# hw-clean (new): flight budget by speed band, body rise, rolling at low speed
# --------------------------------------------------------------------------- #
# Speed bands of the hardware-ready line (project doc claude/safe-gait-plan-0-6p5.md):
#   0-3.2 m/s  pure rolling, 4 wheels down;
#   3.2-4.5    no flight (>= 1 wheel always down; the gait terms ask for 2);
#   4.5-6.5    diagonal-trot flight only, each flight <= ~0.1 s, body rise <= ~1.5 cm.
# Each term returns a normalised violation in [0, 1], so the same function is
# a reward (negative weight) and a CaT constraint (``hw_observations.hw_cat_delta``).


def _ramp(x: torch.Tensor, x0: float, x1: float) -> torch.Tensor:
    """0 at or below ``x0``, 1 at or above ``x1``, linear between."""
    return torch.clamp((x - x0) / max(x1 - x0, 1e-6), min=0.0, max=1.0)


def _after_grace(env: "ManagerBasedRlEnv", grace_s: float) -> torch.Tensor:
    """``[B]`` float: 1 once ``grace_s`` seconds of the episode have passed. The
    robot spawns 1-5 cm above the ground and drops onto its wheels; that drop is
    not a flight phase and not a stance height."""
    return (env.episode_length_buf.float() * float(env.step_dt) >= float(grace_s)).float()


def robot_airborne_time(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    """``[B]`` seconds since the last wheel left the ground, 0 while any wheel
    touches it: the minimum over wheels of the contact sensor's
    ``current_air_time`` (needs ``track_air_time=True``)."""
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    assert air is not None, f"{sensor_name} needs track_air_time=True"
    return air.min(dim=1).values


def flight_budget_excess(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v_fly0: float = 4.5,
    v_fly1: float = 5.0,
    ground_max_s: float = 0.02,
    fly_max_s: float = 0.10,
    band_s: float = 0.04,
    grace_s: float = 0.5,
) -> torch.Tensor:
    """Whole-robot flight longer than the speed band allows, normalised:
    ``clamp((t_air - allowed) / band_s, 0, 1)``.

    ``allowed`` is ``ground_max_s`` (a bump, one substep group) up to a
    commanded |vx| of ``v_fly0`` and ``fly_max_s`` from ``v_fly1`` on (the
    short diagonal flight of a skimming trot: ~0.1 s at 6.5 m/s rises the body
    ~1 cm). Read the command from the rate-limited reference so a dash from
    standstill is held to the low band until it is actually fast."""
    t_air = robot_airborne_time(env, sensor_name)
    vx = env.command_manager.get_command(command_name)[:, 0].abs()
    allowed = ground_max_s + (fly_max_s - ground_max_s) * _ramp(vx, v_fly0, v_fly1)
    c = torch.clamp((t_air - allowed) / max(band_s, 1e-6), min=0.0, max=1.0)
    return c * _after_grace(env, grace_s)


def body_rise_excess(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    pose_command_name: str = "base_pose",
    wheel_radius: float = 0.086,
    margin: float = 0.0,
    hop_max: float = 0.015,
    band: float = 0.02,
    grace_s: float = 0.5,
) -> torch.Tensor:
    """Trunk too high, normalised by ``band`` [m]; the larger of two parts, both
    independent of the terrain (no height rays: driving off a curb or an
    obstacle is not a rise):

    * **stand-tall** (while any wheel is down): the mean, over the GROUNDED
      wheels, of the hip-to-axle height in the base frame (``-z_b`` of the axle
      site; the hips sit at base z 0) above ``h0 - wheel_radius + margin``,
      ``h0`` the pose command's ``default_height``. 0.3545 m at the default pose;
      the PD stance sags below it, so this fires only when the stance legs
      extend past the default standing position (never raised on hw-clean).
    * **hop** (while all wheels are off the ground): the trunk's world z above
      its height at the last step a wheel touched (the take-off), past
      ``hop_max``. A drop off a step lowers z, so only a real hop is charged.

    ``sensor_name`` is the wheel contact sensor (``track_air_time=True``);
    ``site_cfg`` the axle sites in the sensor's wheel order (FL, FR, RL, RR).
    State: one update per env step, shared by the reward and the CaT term."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    # Nested in the CaT observation's params, the cfg arrives unresolved.
    if isinstance(site_cfg.site_ids, slice):
        site_cfg.resolve(env.scene)
    asset: Entity = env.scene[site_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    assert air is not None, f"{sensor_name} needs track_air_time=True"
    down = air <= 0.0                                              # [B, W]
    grounded = down.any(dim=1)                                     # [B]
    z = asset.data.root_link_pos_w[:, 2]

    key = "_xt_rise_takeoff_z"
    step = int(env.common_step_counter)
    cache = getattr(env, key, None)
    if cache is not None and cache[0] == step and cache[1].shape == z.shape:
        takeoff = cache[1]
    else:
        prev = cache[1] if cache is not None and cache[1].shape == z.shape else z.clone()
        fresh = env.episode_length_buf <= 1
        takeoff = torch.where(grounded | fresh, z, prev)
        setattr(env, key, (step, takeoff))

    rel_w = asset.data.site_pos_w[:, site_cfg.site_ids, :] - asset.data.root_link_pos_w.unsqueeze(1)
    B, W, _ = rel_w.shape
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(B, W, 4)
    leg_h = -quat_apply_inverse(quat.reshape(-1, 4), rel_w.reshape(-1, 3)).view(B, W, 3)[..., 2]
    n_down = down.float().sum(dim=1)
    mean_h = (leg_h * down.float()).sum(dim=1) / n_down.clamp(min=1.0)
    nominal = float(env.command_manager.get_term(pose_command_name).cfg.default_height) - float(wheel_radius)

    tall = torch.where(grounded, mean_h - nominal - margin, torch.zeros_like(z))
    hop = torch.where(grounded, torch.zeros_like(z), z - takeoff - hop_max)
    c = torch.clamp(torch.maximum(tall, hop) / max(band, 1e-6), min=0.0, max=1.0)
    return c * _after_grace(env, grace_s)


def low_speed_airborne_wheels(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v_full: float = 2.8,
    v_zero: float = 3.4,
    vy_free: float = 0.25,
    min_air_s: float = 0.04,
    grace_s: float = 0.5,
) -> torch.Tensor:
    """Wheels off the ground for more than ``min_air_s`` while the command can
    be rolled: full charge up to |vx| ``v_full``, none from ``v_zero`` (the
    wheels' own limit, ~3.4 m/s). Lateral commands above ``vy_free`` are exempt
    (the non-steerable wheels need short steps to move sideways). Count of
    wheels, use a negative weight."""
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    assert air is not None, f"{sensor_name} needs track_air_time=True"
    cmd = env.command_manager.get_command(command_name)
    gate = (1.0 - _ramp(cmd[:, 0].abs(), v_full, v_zero)) * (cmd[:, 1].abs() < vy_free).float()
    return (air > min_air_s).float().sum(dim=1) * gate * _after_grace(env, grace_s)
