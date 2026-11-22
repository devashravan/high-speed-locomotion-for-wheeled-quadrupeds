"""Reward functions ported from the go2 reference set into the mjlab API.

NOTE on tracking rewards: :func:`track_lin_vel_xy_exp` and
:func:`track_ang_vel_z_exp` score the xy / yaw error ONLY — no extra z or
roll-pitch penalty term, which is what mjlab's stock
``track_linear_velocity``/``track_angular_velocity`` add. That difference is why
these are re-ported rather than reused.

Accessor translation: ``root_lin_vel_b`` -> ``root_link_lin_vel_b``,
``root_ang_vel_b`` -> ``root_link_ang_vel_b``, ``applied_torque`` ->
``qfrc_actuator``, ``net_forces_w_history`` -> ``force_history`` [B, N, H, 3].
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch


from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

try:  # ground-normal helper (used by mjlab's own `upright` reward)
    from mjlab.tasks.velocity.mdp.terrain_utils import terrain_normal_from_sensors
except Exception:  # pragma: no cover
    terrain_normal_from_sensors = None  # type: ignore

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


# --------------------------------------------------------------------------- #
# Task tracking                                                                #
# --------------------------------------------------------------------------- #


def track_ang_vel_z_exp(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """exp(-(cmd_yaw - w_z_b)^2 / std^2). Yaw only (no roll/pitch term)."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    ang_vel_error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
    return torch.exp(-ang_vel_error / std**2)


# --------------------------------------------------------------------------- #
# Body stability                                                               #
# --------------------------------------------------------------------------- #
def lin_vel_z_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _ROBOT,
    max_vel: float | None = None,
) -> torch.Tensor:
    """v_z^2, optionally with |v_z| clamped first.

    Unclamped this is a squared velocity with no ceiling: measured mean -0.041
    but WORST -3.678 (89x the mean), with Loss/value spiking to 20.7.
    ``max_vel`` bounds the term at ``max_vel^2`` while leaving the gradient
    untouched below the cap.
    """
    asset: Entity = env.scene[asset_cfg.name]
    v = asset.data.root_link_lin_vel_b[:, 2]
    if max_vel is not None:
        v = torch.clamp(v, -max_vel, max_vel)
    return torch.square(v)


def ang_vel_xy_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _ROBOT,
    max_rate: float | None = None,
) -> torch.Tensor:
    """sum(w_xy^2), optionally with each component clamped.

    After capping action_rate / smoothness / lin_vel_z / soft_landing this was
    the largest remaining UNBOUNDED penalty: worst -3.004 against a -0.042 mean
    (71x).
    """
    asset: Entity = env.scene[asset_cfg.name]
    w = asset.data.root_link_ang_vel_b[:, :2]
    if max_rate is not None:
        w = torch.clamp(w, -max_rate, max_rate)
    return torch.sum(torch.square(w), dim=1)


def flat_orientation_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)


# --------------------------------------------------------------------------- #
# Effort / smoothness                                                          #
# --------------------------------------------------------------------------- #
def joint_torques_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """sum(tau^2) over the selected joints (IsaacLab applied_torque -> qfrc_actuator)."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.qfrc_actuator[:, asset_cfg.joint_ids]), dim=1)


def action_rate_l2(
    env: ManagerBasedRlEnv, max_delta: float | None = None
) -> torch.Tensor:
    """sum((a_t - a_{t-1})^2), optionally with the per-joint delta clamped.

    Worst per-step term on stair35 level 13: -11.988 against a -0.075 mean, 160x
    -- the largest single-step penalty in the whole set and more than double the
    joint_acc spike that previously drove Loss/value from 0.022 to 3.257.
    Clamping per joint bounds the sum at ``12 * max_delta^2``.
    """
    d = env.action_manager.action - env.action_manager.prev_action
    if max_delta is not None:
        d = torch.clamp(d, -max_delta, max_delta)
    return torch.sum(torch.square(d), dim=1)


# --------------------------------------------------------------------------- #
# Footstep timing / safety                                                     #
# --------------------------------------------------------------------------- #


def undesired_contacts(
    env: ManagerBasedRlEnv, sensor_name: str, threshold: float
) -> torch.Tensor:
    """Count bodies whose peak contact-force magnitude over history exceeds threshold.

    IsaacLab: max over the force history of ||net_force|| > threshold, summed over
    the sensor's bodies. mjlab exposes ``force_history`` [B, N, H, 3].
    """
    sensor: ContactSensor = env.scene[sensor_name]
    force_history = sensor.data.force_history
    assert force_history is not None, (
        f"sensor '{sensor_name}' must set history_length>0 for undesired_contacts."
    )
    force_mag = torch.norm(force_history, dim=-1)  # [B, N, H]
    is_contact = torch.max(force_mag, dim=-1)[0] > threshold  # [B, N]
    return torch.sum(is_contact.float(), dim=1)


def undesired_load_bearing_contacts(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold: float,
    horizontal_ratio: float = 1.0,
    any_direction_threshold: float | None = None,
) -> torch.Tensor:
    """:func:`undesired_contacts` restricted to LOAD-BEARING contact.

    A history frame counts only when the contact is vertical-dominant
    (``|f_z| >= horizontal_ratio * ||f_xy||`` with ``||f|| > threshold``) —
    weight supported through the limb, the hardware-risk case (a shin resting on
    a step edge). Horizontal-dominant force (brushing a riser face during a
    step-over swing) is free: that is the exact mirror of
    :func:`lift_limb_on_face_contact`'s trigger test, so the stick cannot tax the
    carrot's trigger state (measured -0.185/s shank tax while lift earned ~0).

    ``any_direction_threshold`` is a direction-blind backstop: above this
    magnitude the contact is penalized regardless of direction, so a shin WEDGED
    between open-riser treads (large horizontal jam forces) stays priced. Frame
    convention: world z is vertical — exact on stairs (horizontal tread boxes)
    and conservative on tilted plates and slopes.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    force_history = sensor.data.force_history  # [B, N, H, 3]
    assert force_history is not None, (
        f"sensor '{sensor_name}' must set history_length>0 for "
        "undesired_load_bearing_contacts."
    )
    f_vert = torch.abs(force_history[..., 2])
    f_horiz = torch.norm(force_history[..., :2], dim=-1)
    f_mag = torch.norm(force_history, dim=-1)
    bad = (f_mag > threshold) & (f_vert >= horizontal_ratio * f_horiz)
    if any_direction_threshold is not None:
        bad = bad | (f_mag > any_direction_threshold)
    is_contact = bad.any(dim=-1)  # [B, N] — any frame in history
    return torch.sum(is_contact.float(), dim=1)


# --------------------------------------------------------------------------- #
# Diagonal-pair leg symmetry (joint_mirror)                                    #
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Termination                                                                  #
# --------------------------------------------------------------------------- #
def is_terminated(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1.0 for envs terminated this step (excluding time-outs)."""
    return env.termination_manager.terminated.float()


# =========================================================================== #
# FULL reward set (foot kinematics via mjlab SITES, terrain via mjlab terrain  #
# sensors / terrain_normal_from_sensors).                                      #
# =========================================================================== #
def _cmd_norm(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    c = env.command_manager.get_command(command_name)
    return torch.norm(c[:, :2], dim=1) + torch.abs(c[:, 2])


def joint_acc_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def energy(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """sum(|joint_vel| * |torque|) (IsaacLab applied_torque -> qfrc_actuator)."""
    asset: Entity = env.scene[asset_cfg.name]
    jv = asset.data.joint_vel[:, asset_cfg.joint_ids]
    jt = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(jv) * torch.abs(jt), dim=-1)


def smoothness(
    env: ManagerBasedRlEnv, max_delta: float | None = None
) -> torch.Tensor:
    """sum((a_t - 2 a_{t-1} + a_{t-2})^2) (action jerk), optionally clamped.

    Worst per-step -5.852 against a -0.027 mean: 217x, the highest ratio of any
    term. Clamping per joint bounds the sum at ``12 * max_delta^2``.
    """
    am = env.action_manager
    d = am.action - 2.0 * am.prev_action + am.prev_prev_action
    if max_delta is not None:
        d = torch.clamp(d, -max_delta, max_delta)
    return torch.sum(torch.square(d), dim=1)


def joint_deviation_l1(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(diff), dim=1)


def base_height(
    env: ManagerBasedRlEnv,
    target_height: float,
    sensor_name: str | None = None,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """(root_z_above_terrain - target)^2, gated by uprightness.

    Height is the per-frame terrain clearance from ``sensor_name`` (a
    ``TerrainHeightSensor``) when given, else absolute world z (flat-ground
    correct).
    """
    asset: Entity = env.scene[asset_cfg.name]
    if sensor_name is not None:
        sensor = env.scene[sensor_name]
        height = sensor.data.heights.mean(dim=1)  # clearance of the base frame
        reward = torch.square(height - target_height)
    else:
        reward = torch.square(asset.data.root_link_pos_w[:, 2] - target_height)
    reward = reward * (torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7)
    return reward


def _ground_normal(env: ManagerBasedRlEnv, sensor_names: tuple[str, ...]) -> torch.Tensor | None:
    if terrain_normal_from_sensors is None:
        return None
    try:
        return terrain_normal_from_sensors(env, sensor_names)
    except Exception:
        return None


def joint_pos_limits(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Penalty as joints approach their soft position limits (5% margin)."""
    asset: Entity = env.scene[asset_cfg.name]
    soft = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    soft_lower = soft[..., 0]
    soft_upper = soft[..., 1]
    pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    margin = 0.05 * (soft_upper - soft_lower)
    lower_violation = torch.clamp(soft_lower + margin - pos, min=0.0)
    upper_violation = torch.clamp(pos - soft_upper + margin, min=0.0)
    return torch.sum(lower_violation + upper_violation, dim=1)


def joint_vel_limits(
    env: ManagerBasedRlEnv,
    soft_ratio: float = 0.9,
    max_violation: float = 5.0,
    vel_limit: float = 30.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Quadratic penalty on joint speed above a soft limit.

    mjlab has no per-joint ``soft_joint_vel_limits``, so this takes a
    configurable ``vel_limit`` (go2 reference ~30 rad/s) x ``soft_ratio``.
    """
    asset: Entity = env.scene[asset_cfg.name]
    vel = torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids])
    violation = torch.clamp(vel - vel_limit * soft_ratio, min=0.0, max=max_violation)
    return torch.sum(torch.square(violation), dim=1)


def stand_still(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.1,
    velocity_threshold: float = 0.1,
    upright_gravity_z: float = -0.94,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Pose-error penalty when commanded-still AND measured-still AND upright."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    pose_error = torch.sum(
        torch.abs(
            asset.data.joint_pos[:, asset_cfg.joint_ids]
            - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
        ),
        dim=1,
    )
    cmd_norm = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    meas_norm = torch.norm(asset.data.root_link_lin_vel_w[:, :2], dim=1) + torch.abs(
        asset.data.root_link_ang_vel_b[:, 2]
    )
    upright = asset.data.projected_gravity_b[:, 2] < upright_gravity_z
    return pose_error * (
        (cmd_norm < command_threshold) & (meas_norm < velocity_threshold) & upright
    )


def joint_pos_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
) -> torch.Tensor:
    """L2 leg-pose deviation, scaled up when standing; uprightness-gated."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = torch.norm(env.command_manager.get_command(command_name), dim=1)
    body_vel = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    running = torch.norm(
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids],
        dim=1,
    )
    reward = torch.where(
        torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold),
        running,
        stand_still_scale * running,
    )
    reward = reward * (torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7)
    return reward


def ipsilateral_foot_distance(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    min_distance: float,
    command_name: str,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalise same-side front/rear feet getting closer than ``min_distance``.

    Uses foot SITES (order FL, FR, RL, RR via ``site_ids``).
    """
    asset: Entity = env.scene[asset_cfg.name]
    foot = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
    fr_rr = torch.norm(foot[:, 1, :2] - foot[:, 3, :2], dim=-1)
    fl_rl = torch.norm(foot[:, 0, :2] - foot[:, 2, :2], dim=-1)
    penalty = torch.square(torch.clamp(min_distance - fr_rr, min=0.0))
    penalty += torch.square(torch.clamp(min_distance - fl_rl, min=0.0))
    return penalty * (_cmd_norm(env, command_name) > command_threshold).float()


def feet_slide(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalise foot horizontal speed while that foot is in contact.

    Foot velocity via SITES; contact via the feet contact sensor force history.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    assert fh is not None
    contacts = torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > 1.0  # [B, N]
    asset: Entity = env.scene[asset_cfg.name]
    foot_vel = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    return torch.sum(foot_vel.norm(dim=-1) * contacts.float(), dim=1)


def soft_landing(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    command_threshold: float = 0.1,
    max_force: float | None = None,
    lateral_relax_max: float = 0.0,
    vy_ref: float = 0.4,
) -> torch.Tensor:
    """Penalise peak impact force at first contact (gated on a moving command).

    ``lateral_relax_max`` > 0 scales the penalty by
    ``1 - lateral_relax_max * min(1, |vy_cmd| / vy_ref)``: sidestepping needs
    touchdowns, so a lateral command should not be taxed for them.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    first_contact = sensor.compute_first_contact(env.step_dt).float()
    fh = sensor.data.force_history
    assert fh is not None
    force_mag = torch.max(fh.norm(dim=-1), dim=-1)[0]  # [B, N] peak over history
    if max_force is not None:
        # Raw contact force is genuinely unbounded -- measured up to 2777 N on a
        # single landing, giving a -6.234 single-step term against a -0.040 mean.
        # Clamping per foot bounds it while keeping the gradient below the cap.
        force_mag = torch.clamp(force_mag, max=max_force)
    penalty = torch.sum(force_mag * first_contact, dim=1)
    if lateral_relax_max > 0.0:
        vy = env.command_manager.get_command(command_name)[:, 1].abs()
        penalty = penalty * (1.0 - lateral_relax_max * torch.clamp(vy / vy_ref, max=1.0))
    return penalty * (_cmd_norm(env, command_name) > command_threshold).float()


def soft_landing_impulse_rate(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    command_threshold: float = 0.1,
    max_force_rate: float = 10000.0,
) -> torch.Tensor:
    """Penalise abrupt force rise (|F_t - F_{t-1}|/dt) at touchdown."""
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history  # [B, N, H, 3], index 0 = most recent
    assert fh is not None and fh.shape[2] >= 2
    mag = fh.norm(dim=-1)  # [B, N, H]
    delta = torch.abs(mag[:, :, 0] - mag[:, :, 1]) / env.step_dt
    delta = torch.clamp(delta, max=max_force_rate)
    first_contact = sensor.compute_first_contact(env.step_dt).float()
    penalty = torch.sum(delta * first_contact, dim=1)
    return penalty * (_cmd_norm(env, command_name) > command_threshold).float()


def _dirw_from(psi: torch.Tensor, cmd_xy: torch.Tensor) -> torch.Tensor:
    """World-frame unit vector of ``cmd_xy`` expressed at heading ``psi``."""
    c, s = torch.cos(psi), torch.sin(psi)
    d = torch.stack(
        [c * cmd_xy[:, 0] - s * cmd_xy[:, 1],
         s * cmd_xy[:, 0] + c * cmd_xy[:, 1]],
        dim=1,
    )
    return d / torch.norm(d, dim=1, keepdim=True).clamp(min=1e-6)


def directional_progress(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.1,
    max_progress_rate: float = 1.5,
    asset_cfg: SceneEntityCfg = _ROBOT,
    cmd_cap_factor: float | None = None,
) -> torch.Tensor:
    """Dense reward for NEW base displacement along the commanded direction.

    ``cmd_cap_factor`` (None = off): cap the paid rate at
    ``cmd_cap_factor * |cmd_xy|`` as well as ``max_progress_rate``. Without it the
    term pays progress up to ``max_progress_rate`` whatever the command, so
    driving faster than commanded earns more (measured: 2.0 -> 2.32 m/s).

    HIGH-WATER-MARK form: a ``clamp(rate, min=0)`` pays full rate on every
    approach while retreat is free, so oscillating against an obstacle re-earns
    the same metre of ground indefinitely (measured: progress farmed at 0.30/s
    while the stall carrots idled, and the robot pushed back and retried instead
    of stepping over). A per-leg cumulative projection is tracked with its
    maximum, and only increments BEYOND that maximum pay. True climbers earn
    identical totals; an oscillator earns nothing until it passes its old
    frontier; backing off to re-angle stays free rather than penalized.

    ANCHORED TO THE COMMANDED HEADING, not to a frozen one. Freezing
    ``R(heading_at_leg_start)`` for a whole leg diverges from
    ``XTerraVelocityCommand``, which integrates the INSTANTANEOUS yaw
    (``expected_net_dx += (cos(yaw_t)*vx - sin(yaw_t)*vy)*dt``): legs last 10 s
    and a commanded yaw of up to 1.0 rad/s rotates the robot several radians
    within one. Measured mismatch between the frozen anchor and where the command
    actually pointed: p50 60.9 deg, p90 142.8, with 32.0% of moving samples beyond
    90 deg -- the anchor pointed BEHIND the command a third of the time. Harmless
    while progress merely clamped at zero, but ``off_direction_penalty`` is
    signed, so it charged the robot for obeying its own yaw command.

    The anchor instead evolves by the COMMANDED yaw rate from the leg's starting
    heading. Actual yaw is never read after the leg anchor, so an UNCOMMANDED
    turn-around cannot re-aim the reward.

    WORLD-ANCHORED per command leg: projecting onto the commanded direction in
    the CURRENT body frame lets yaw re-orientation re-aim the reward, and the
    policy learned to TURN AROUND at stair faces and harvest full progress income
    walking away across flat ground (a one-off ~1 reward turn cost bought a
    permanent ~+0.8/s flat subsidy). The commanded direction is frozen in the
    WORLD frame when the leg starts (``dir_w = R(heading_at_sample) @ cmd_xy``,
    the ``expected_net`` construction of :class:`XTerraVelocityCommand`) and the
    cum/high-water ledger resets per leg, so motion away from where the command
    pointed is negative cumulative progress. A resample (detected by a cmd_xy
    value change; resets resample too) starts a fresh leg, so reversed legs still
    accumulate fresh ground in their own direction. The leg-boundary step's delta
    (respawn teleport / mixed-command motion) is dropped rather than attributed.
    """
    asset: Entity = env.scene[asset_cfg.name]
    root_xy = asset.data.root_link_pos_w[:, :2]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.norm(cmd_xy, dim=1)
    prev = getattr(env, "_xt_dirprog_prev", None)
    if prev is None or prev.shape[0] != root_xy.shape[0]:
        env._xt_dirprog_prev = root_xy.clone()
        env._xt_dirprog_cum = torch.zeros(env.num_envs, device=env.device)
        env._xt_dirprog_hwm = torch.zeros(env.num_envs, device=env.device)
        env._xt_dirprog_cmd = cmd_xy.clone()
        # Anchor NOW: the stored cmd matches next step's, so the leg-change
        # branch won't fire — a zero anchor here would never be replaced
        # and the term would silently pay 0 forever.
        env._xt_dirprog_psides = asset.data.heading_w.clone()
        env._xt_dirprog_dirw = _dirw_from(env._xt_dirprog_psides, cmd_xy)
        return torch.zeros(env.num_envs, device=env.device)
    delta_w = root_xy - prev
    env._xt_dirprog_prev = root_xy.clone()

    new_leg = (
        torch.any(cmd_xy != env._xt_dirprog_cmd, dim=1)
        | (env.episode_length_buf <= 1)
    )
    if torch.any(new_leg):
        keep = ~new_leg
        # A new leg re-anchors the COMMANDED heading to the actual one; from
        # there it evolves by the commanded yaw rate alone.
        env._xt_dirprog_psides = torch.where(
            keep, env._xt_dirprog_psides, asset.data.heading_w
        )
        env._xt_dirprog_cmd = torch.where(
            keep.unsqueeze(1), env._xt_dirprog_cmd, cmd_xy
        )
        env._xt_dirprog_cum = env._xt_dirprog_cum * keep.float()
        env._xt_dirprog_hwm = env._xt_dirprog_hwm * keep.float()

    # Direction is rebuilt EVERY step from the commanded heading, not held
    # frozen for the whole 10 s leg (see the note above the function).
    env._xt_dirprog_dirw = _dirw_from(env._xt_dirprog_psides, cmd_xy)
    proj = torch.sum(delta_w * env._xt_dirprog_dirw, dim=1)
    proj = torch.where(new_leg, torch.zeros_like(proj), proj)
    env._xt_dirprog_cum = env._xt_dirprog_cum + proj
    new_ground = torch.clamp(env._xt_dirprog_cum - env._xt_dirprog_hwm, min=0.0)
    # Published for terrain_height_gain, which gates on genuinely NEW ground so
    # that bobbing at a step edge cannot re-earn the same metre of climb. Sharing
    # this ledger means there is one anti-farming mechanism, not two.
    env._xt_dirprog_new_ground = new_ground
    env._xt_dirprog_hwm = torch.maximum(env._xt_dirprog_hwm, env._xt_dirprog_cum)

    # Integrate the COMMANDED yaw rate for the next step. Actual yaw is never
    # used after the leg anchor, which is what keeps the turn-around exploit shut.
    wz_cmd = env.command_manager.get_command(command_name)[:, 2]
    env._xt_dirprog_psides = env._xt_dirprog_psides + wz_cmd * env.step_dt

    rate = torch.clamp(new_ground / env.step_dt, min=0.0, max=max_progress_rate)
    if cmd_cap_factor is not None:
        rate = torch.minimum(rate, float(cmd_cap_factor) * cmd_norm)
    moving = (cmd_norm > command_threshold).float()
    return rate * moving


def off_direction_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    lateral_scale: float = 0.5,
    dead_zone: float = 0.1,
    max_rate: float = 1.5,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Penalise world-frame motion that is NOT along the commanded direction.

    ``directional_progress`` clamps at zero, so retreating is merely unrewarded,
    never punished -- deliberate, to leave backing-off-to-re-angle free. Measured
    consequence: runs sit at 0.91-0.97 body-frame tracking while travelling -2.0
    to -2.6 m in WORLD frame, i.e. turning around and walking away is free.

    HORIZONTAL only: ``d_hat`` comes from ``cmd_xy``, so vertical velocity never
    enters and descending a staircase is never mistaken for going the wrong way.

    The dead zone preserves the re-angling allowance. Reuses
    ``directional_progress``'s world anchor, so both terms agree on which way
    "forward" is; returns 0 before that anchor exists.
    """
    asset: Entity = env.scene[asset_cfg.name]
    dirw = getattr(env, "_xt_dirprog_dirw", None)
    if dirw is None:
        return torch.zeros(env.num_envs, device=env.device)

    v_xy = asset.data.root_link_lin_vel_w[:, :2]
    along = torch.sum(v_xy * dirw, dim=1)
    perp = torch.norm(v_xy - along.unsqueeze(1) * dirw, dim=1)

    back = torch.clamp(-along - dead_zone, min=0.0)
    side = torch.clamp(perp - dead_zone, min=0.0)
    cmd_norm = torch.norm(
        env.command_manager.get_command(command_name)[:, :2], dim=1
    )
    pen = torch.clamp(back + lateral_scale * side, max=max_rate)
    return pen * (cmd_norm > command_threshold).float()


# ---- model-based gait stylizer (trot cadence + Raibert foothold) ---------- #


