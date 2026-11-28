"""Custom reward functions for xTerra velocity tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING

import importlib
import math

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def energy_consumption(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize energy consumption: sum(|torque * joint_vel|).

    Mechanical power must pair JOINT-space torque with joint velocity:
    ``qfrc_actuator`` is actuator force mapped through the transmission into
    joint space (gear ratios included), indexed by the same resolved joint ids
    as ``joint_vel``. An ``actuator_force[:, :num_joints]`` slice instead mixes
    actuator-space rows with joint-space columns.
    """
    asset: Entity = env.scene[asset_cfg.name]
    jnt_ids = asset_cfg.joint_ids
    joint_vel = asset.data.joint_vel[:, jnt_ids]
    torques = asset.data.qfrc_actuator[:, jnt_ids]
    return torch.sum(torch.abs(torques * joint_vel), dim=1)


def joint_displacement_l1(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize joint positions deviating from default (L1 norm)."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)


def stand_still_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize joint motion when no velocity command is given."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    cmd_norm = torch.norm(command[:, :3], dim=1)
    no_command = (cmd_norm < command_threshold).float()
    joint_deviation = torch.sum(
        torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1
    )
    return no_command * joint_deviation


def no_command_base_velocity(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    wheel_asset_cfg: SceneEntityCfg | None = None,
    max_lin_vel: float | None = None,
    max_ang_vel: float | None = None,
    max_wheel_vel: float | None = None,
) -> torch.Tensor:
    """Penalise residual base motion when commanded to stand still.

    The exp tracking kernels saturate — a slow creep at zero command still
    scores near-max reward — so on a WHEELED robot nothing pins the wheels to a
    dead stop. This is the missing linear penalty: ``||v_xy||^2 + w_z^2`` in the
    base frame, masked to the no-command envelope, giving a gradient all the way
    to zero that the saturating exp reward does not.

    If ``wheel_asset_cfg`` is given, the wheel joints' velocity magnitude is
    added under the same gate — wheel velocity is well-defined even though a
    wheel's *position* drifts unbounded (why the pose-based ``stand_still``
    excludes the wheels).

    THE CLAMPS bound the spikiest term in the set: an unbounded sum of squared
    velocities dominated by the wheel slice (a free-spinning wheel reaches
    ~59 rad/s = 5.1 m/s at the 0.086 m radius, so four give ``4 * 59^2 = 13924``,
    i.e. -139 in a single step at the -1e-2 weight). Measured mean -0.0008
    against a -0.3238 worst, a 403x ratio. Beyond a modest creep the extra
    magnitude carries no usable gradient. Each component is clamped
    independently before squaring; ``None`` leaves that component unbounded.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    cmd_norm = torch.norm(command[:, :3], dim=1)
    no_command = (cmd_norm < command_threshold).float()

    v_xy = asset.data.root_link_lin_vel_b[:, :2]
    w_z = asset.data.root_link_ang_vel_b[:, 2]
    if max_lin_vel is not None:
        v_xy = torch.clamp(v_xy, -max_lin_vel, max_lin_vel)
    if max_ang_vel is not None:
        w_z = torch.clamp(w_z, -max_ang_vel, max_ang_vel)

    penalty = torch.sum(torch.square(v_xy), dim=1) + torch.square(w_z)

    if wheel_asset_cfg is not None:
        wheel_asset: Entity = env.scene[wheel_asset_cfg.name]
        wheel_vel = wheel_asset.data.joint_vel[:, wheel_asset_cfg.joint_ids]
        if max_wheel_vel is not None:
            wheel_vel = torch.clamp(wheel_vel, -max_wheel_vel, max_wheel_vel)
        penalty = penalty + torch.sum(torch.square(wheel_vel), dim=1)

    return no_command * penalty


def zero_command_speed(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    wz_scale: float = 0.5,
    max_speed: float = 1.0,
    max_yaw_rate: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Linear penalty on base speed while the LINEAR command is zero.

    ``||v_xy||`` [m/s] (base frame, clamped at ``max_speed``) whenever
    ``||cmd_xy|| < command_threshold``, so a pure spin in place is held to zero
    translation too, plus ``wz_scale * |w_z|`` (clamped at ``max_yaw_rate``) when
    the yaw command is also zero. Use a negative weight.

    :func:`no_command_base_velocity` squares the speed: a 0.1 m/s creep costs
    0.01 of it (weight -0.005 in Phase1), so nothing pulls the last few cm/s out
    and the sweep's standing and spinning cases drift at 0.05-0.14 m/s
    (``stand_speed_rms`` 0.11-0.14, ``spin_*`` vx 0.05-0.10). The L1 form keeps a
    constant gradient down to zero, and it is gated on the linear command alone,
    which the all-axes gate of the squared term is not. Bounded by the clamps;
    a push at standstill (~0.5 m/s for half a second) costs about 0.5 at -2."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    lin_zero = (torch.norm(command[:, :2], dim=1) < command_threshold).float()
    all_zero = lin_zero * (command[:, 2].abs() < command_threshold).float()
    speed = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1).clamp(max=max_speed)
    yaw = asset.data.root_link_ang_vel_b[:, 2].abs().clamp(max=max_yaw_rate)
    return lin_zero * speed + all_zero * wz_scale * yaw


def axis_gated_zero_command(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    command_threshold: float = 0.05,
    deadzone: float = 0.03,
    yaw_deadzone: float = 0.03,
    max_speed: float = 1.0,
    max_yaw_rate: float = 1.0,
    wheel_radius: float = 0.086,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    wheel_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_wheel_joint",)),
) -> torch.Tensor:
    """Per-axis penalty on motion along an axis whose command is zero. Use a negative weight.

    * body vx (base frame, m/s) only while the commanded vx is within ``command_threshold`` of zero;
    * body vy only while the commanded vy is;
    * yaw rate (rad/s) only while the commanded yaw rate is;
    * mean wheel rim speed (``|joint_vel| * wheel_radius``, m/s) only while the WHOLE twist command is
      zero (a commanded spin or sidestep needs spinning wheels).

    Each term is the excess over a dead zone, clamped: ``min(relu(|v| - deadzone), max)``. The dead zone
    is the noise floor of the commanded-zero axes in the 4400 sweep (B/lateral, B/spin_*, D/stand_*:
    mean |v| 0.006-0.040 m/s, 95th percentile 0.02-0.16 m/s including push recovery, mean |wz|
    0.008-0.058 rad/s), so a policy already at that floor pays nothing and only drift above it is charged.
    Unlike :func:`zero_command_speed`, which charges ``||v_xy||`` whenever the LINEAR command is zero,
    a commanded sidestep is not charged for its vy, and a commanded forward speed is not charged for
    sway the policy needs, while an axis commanded to zero is held there."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    v = asset.data.root_link_lin_vel_b
    wz = asset.data.root_link_ang_vel_b[:, 2]
    zero_x = (command[:, 0].abs() < command_threshold).float()
    zero_y = (command[:, 1].abs() < command_threshold).float()
    zero_w = (command[:, 2].abs() < command_threshold).float()

    def excess(x: torch.Tensor, dz: float, hi: float) -> torch.Tensor:
        return torch.clamp(torch.relu(x.abs() - dz), max=hi)

    pen = zero_x * excess(v[:, 0], deadzone, max_speed)
    pen = pen + zero_y * excess(v[:, 1], deadzone, max_speed)
    pen = pen + zero_w * excess(wz, yaw_deadzone, max_yaw_rate)
    rim = asset.data.joint_vel[:, wheel_cfg.joint_ids].abs().mean(dim=1) * wheel_radius
    return pen + zero_x * zero_y * zero_w * excess(rim, deadzone, max_speed)


def feet_air_time_variance(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    max_air_time: float = 0.4,
) -> torch.Tensor:
    """Penalize variance in SWING DURATION across feet (gait symmetry).

    ``max_air_time`` CLAMPS each foot's air time before the variance, and is NOT
    optional: ``current_air_time`` grows without bound while a foot stays
    airborne, so the raw variance grows QUADRATICALLY with time-since-liftoff
    (one foot up for T seconds gives ``var = 3T^2/16`` — 0.75 at T=2 s but 169
    at T=30 s, against a total tracking budget of +2.0; at weight -0.5 that is
    -84/step). That tail punished surviving longer and collapsed a StairRough
    run; it is ~0 for a trained trot (T~0.2 s -> var 0.008) and explodes
    precisely in the tripod/fall regime it was meant to police.

    The default 0.4 s sits just above the p99 swing of a healthy policy (flat
    p90 0.175 s; stair p90 0.215 s, p99 0.345 s), so a normal gait is never
    differentially penalised. Bounded contribution: max ``3*0.4^2/16 = 0.03``.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    data = sensor.data
    current_air_time = data.current_air_time
    assert current_air_time is not None
    air = torch.clamp(current_air_time, max=max_air_time)
    return torch.var(air, dim=1)


# --------------------------------------------------------------------------- #
# Attitude / uprightness                                                       #
# --------------------------------------------------------------------------- #
def orientation_command(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize attitude error against the COMMANDED base pitch/roll.

    The commanded attitude ``(pitch, roll)`` (``command[:, 1:3]`` of a
    ``UniformBasePoseCommand``) implies a target projected-gravity vector in
    the base frame (ZYX convention, yaw-free)::

        g_target = [sin(pitch), −sin(roll)·cos(pitch), −cos(roll)·cos(pitch)]

    and the penalty is the squared xy error ``‖g_proj,xy − g_target,xy‖²`` —
    smooth, quaternion-free, and EXACTLY ``flat_orientation_l2`` when the
    command is (0, 0). Positive pitch tips the base +x axis downward; positive
    roll tips +y downward.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    pitch_cmd, roll_cmd = cmd[:, 1], cmd[:, 2]
    g_target_x = torch.sin(pitch_cmd)
    g_target_y = -torch.sin(roll_cmd) * torch.cos(pitch_cmd)
    g = asset.data.projected_gravity_b
    return torch.square(g[:, 0] - g_target_x) + torch.square(g[:, 1] - g_target_y)


# --- Per-command tracking std ---------------------------------------------
# A SINGLE global tracking std cannot serve slow and fast commands at once: the
# exp kernel exp(-e^2/std^2) is FLAT once e >> std, so a std wide enough to give
# gradient on a fast (high-error) command is far too loose on a slow one (0.3 m/s
# off a 0.5 m/s command still scores exp(-0.09/1.04)=0.92 -- no precision
# incentive; the sweep showed cmd 0.5 -> achieved 0.20). Coupling std PER ENV to
# that env's commanded magnitude fixes both ends at once:
#   std_i = clip(k * ||cmd_i||, std_min, std_max)
# At cmd 0.5, std=0.25 -> the 0.3 error scores exp(-0.09/0.0625)=0.24 with a ~4x
# stronger gradient; at high commands std grows so the fast-command gradient
# survives. Stateless and per-env: no EMA, no curriculum coupling. Standing envs
# (||cmd||=0) get std_min, the tightest, so they must actually hold still.
def _band_std_k_lin(env, cmd_xy: torch.Tensor, k_default: float):
    """Band-adaptive std coefficient for the 2-D linear kernel.

    ``mdp.curriculums.speed_levels`` publishes a per-axis coefficient
    ``k_a = kappa * rel_err_a``. The linear kernel scores ``||cmd_xy - v_xy||``
    and is NOT separable into x and y, so it takes ONE std, blended per env by
    that env's own command composition (a forward command judged by the x band's
    difficulty, a lateral one by the y band's). The blend is continuous in
    ``cmd``: a piecewise-constant std would hand near-identical commands
    different rewards for identical tracking quality.

    Falls back to the static ``k_default`` when no speed curriculum is running
    or before its first call.
    """
    if getattr(env, "_xt_speed_stdk_x", None) is None:
        return k_default
    ax, ay = cmd_xy[:, 0].abs(), cmd_xy[:, 1].abs()
    kx = _axis_band_k(env, "x", ax)
    ky = _axis_band_k(env, "y", ay)
    return (ax * kx + ay * ky) / (ax + ay + 1e-6)


def _axis_band_k(env, axis: str, mag: torch.Tensor):
    """Blend an axis's LOW- and HIGH-band std coefficients by command magnitude.

    Each band learns its own coefficient from its own tracking error; this
    interpolates linearly between the two band centres so std stays CONTINUOUS
    in ``||cmd||`` (a hard switch would reward identical tracking differently
    for two near-identical commands).
    """
    k_lo = float(getattr(env, f"_xt_speed_stdk_lo_{axis}", 0.4))
    k_hi = float(getattr(env, f"_xt_speed_stdk_{axis}", 0.4))
    c_lo = float(getattr(env, f"_xt_speed_c_lo_{axis}", 0.35))
    c_hi = float(getattr(env, f"_xt_speed_c_hi_{axis}", 1.0))
    u = ((mag - c_lo) / max(c_hi - c_lo, 1e-6)).clamp(0.0, 1.0)
    return (1.0 - u) * k_lo + u * k_hi


def _percmd_err2(
    env: "ManagerBasedRlEnv",
    cmd: torch.Tensor,
    v: torch.Tensor,
    k: float,
    std_min: float,
    std_max: float,
    anisotropic: bool,
    std_min_y: float | None,
) -> torch.Tensor:
    """Normalised squared tracking error for the per-command-std kernels.

    ISOTROPIC (default): one std from ``||cmd_xy||`` applied to the 2-D error,
    ``||e||^2 / std^2``, with ``std = clip(k*|cmd|, std_min, std_max)``. A
    too-small ``std_max`` makes the gradient VANISH at high command.

    ANISOTROPIC: per-axis std, ``(e_x/std_x)^2 + (e_y/std_y)^2``, with
    ``std_i = clip(k|cmd_i|, min_i, max)``. Still ONE reward term, so the exp of
    this sum is the PRODUCT of two per-axis kernels -- conjunctive, and it does
    NOT change the number of terms. (SPLITTING tracking into two separately
    weighted reward terms instead raised the standing-still payout
    1.04 -> 2.40/step, an alive bonus that stalled traversal. A product has no
    such effect.)

    Why it matters for DRIFT: isotropically std comes from ``||cmd_xy||``, so a
    fast STRAIGHT run (cmd_y = 0) makes the y kernel as wide as the x one and
    lateral drift becomes nearly free. Measured at cmd_x 3.6: drift |v_y| p50
    0.10 / p90 0.33 m/s costs only 0.5% of the tracking reward at std 1.44; with
    std_y floored at 0.30 the same drift costs 11% (~22x the pressure) while the
    x kernel is untouched.
    """
    e = cmd - v
    if not anisotropic:
        k_eff = _band_std_k_lin(env, cmd, k)
        std = torch.clamp(k_eff * torch.norm(cmd, dim=1), std_min, std_max)
        return torch.sum(torch.square(e), dim=1) / (std * std)
    # Per-axis std: the curriculum publishes an x and a y coefficient separately,
    # so each axis is scaled by how well the fleet currently tracks THAT axis --
    # no blending across axes. Falls back to the static k with no speed
    # curriculum running, matching _band_std_k_lin.
    ax, ay = cmd[:, 0].abs(), cmd[:, 1].abs()
    if getattr(env, "_xt_speed_stdk_x", None) is None:
        kx = ky = torch.full_like(ax, float(k))
    else:
        kx = _axis_band_k(env, "x", ax)
        ky = _axis_band_k(env, "y", ay)
    std_x = torch.clamp(kx * ax, std_min, std_max)
    std_y = torch.clamp(
        ky * ay, std_min if std_min_y is None else std_min_y, std_max
    )
    return torch.square(e[:, 0] / std_x) + torch.square(e[:, 1] / std_y)


def track_lin_vel_xy_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.5,
    anisotropic: bool = False,
    std_min_y: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """exp(-||cmd_xy - v_xy||^2 / std_i^2), std_i = clip(k||cmd_xy||, min, max).

    ``k`` is the FALLBACK coefficient: when a speed curriculum is running it is
    replaced per env by the band-adaptive coefficient (see
    :func:`_band_std_k_lin`).

    ``anisotropic=True`` switches to a per-axis std (see :func:`_percmd_err2`),
    which is what actually charges for lateral drift during a straight run.
    Default False keeps the isotropic behaviour bit-for-bit.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    err2 = _percmd_err2(
        env, cmd, asset.data.root_link_lin_vel_b[:, :2],
        k, std_min, std_max, anisotropic, std_min_y,
    )
    return torch.exp(-err2)


def track_avg_lin_vel_xy_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.5,
    window_s: float = 1.0,
    anisotropic: bool = False,
    std_min_y: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-command-std variant of the averaged-velocity tracking term.

    Same 1 s-EMA-of-velocity logic as go2_parity_rewards.track_avg_lin_vel_xy_exp
    (state on ``env._xt_avgvel_{ema,cmd}``, shared with it), but std is coupled
    per env to ``||cmd_xy||`` exactly as :func:`track_lin_vel_xy_percmd_exp`.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    v = asset.data.root_link_lin_vel_b[:, :2]
    alpha = min(float(env.step_dt) / max(float(window_s), 1e-3), 1.0)
    ema = getattr(env, "_xt_avgvel_ema", None)
    prev_cmd = getattr(env, "_xt_avgvel_cmd", None)
    if ema is None or ema.shape != v.shape or prev_cmd is None:
        ema = v.clone()
    else:
        just_reset = env.episode_length_buf <= 1
        new_leg = torch.any(cmd != prev_cmd, dim=1) | just_reset
        smoothed = (1.0 - alpha) * ema + alpha * v
        ema = torch.where(new_leg.unsqueeze(1), v, smoothed)
    env._xt_avgvel_ema = ema.detach()
    env._xt_avgvel_cmd = cmd.clone()
    return torch.exp(
        -_percmd_err2(env, cmd, ema, k, std_min, std_max, anisotropic, std_min_y)
    )


def track_ang_vel_z_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """exp(-(cmd_yaw - w_z)^2 / std_i^2), std_i = clip(k|cmd_yaw|, min, max).

    Yaw is in rad/s, so it runs its OWN per-command std on the yaw command
    (feeding a linear m/s std into the angular kernel is a units bug), with its
    own band-adaptive coefficient ``_xt_speed_stdk_yaw``.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_yaw = env.command_manager.get_command(command_name)[:, 2]
    err2 = torch.square(cmd_yaw - asset.data.root_link_ang_vel_b[:, 2])
    k_eff = (
        k
        if getattr(env, "_xt_speed_stdk_yaw", None) is None
        else _axis_band_k(env, "yaw", cmd_yaw.abs())
    )
    std = torch.clamp(k_eff * cmd_yaw.abs(), std_min, std_max)
    return torch.exp(-err2 / (std * std))


def _percmd_axis_err2(
    env: "ManagerBasedRlEnv",
    axis: str,
    cmd_a: torch.Tensor,
    v_a: torch.Tensor,
    k: float,
    std_min: float,
    std_max: float,
) -> torch.Tensor:
    """``((cmd_a − v_a) / std_a)²`` with ``std_a = clip(k_a·|cmd_a|, min, max)``.

    Single-axis counterpart of :func:`_percmd_err2`: each split kernel takes its
    std from its OWN command component and its OWN band coefficient, with no
    blending across axes. ``k`` is the fallback used when no speed curriculum is
    running.
    """
    mag = cmd_a.abs()
    if getattr(env, f"_xt_speed_stdk_{axis}", None) is None:
        k_eff = torch.full_like(mag, float(k))
    else:
        k_eff = _axis_band_k(env, axis, mag)
    std = torch.clamp(k_eff * mag, std_min, std_max)
    return torch.square((cmd_a - v_a) / std)


def track_lin_vel_x_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-command-std variant of :func:`track_lin_vel_x_exp` (forward axis).

    ``exp(−(cmd_x − v_x_b)² / std_x²)`` with ``std_x = clip(k|cmd_x|, min, max)``.

    Required when a :func:`~..curriculums.speed_levels` curriculum ramps the x
    cap: a fixed-``std`` kernel is FLAT once the error exceeds ``std``, so a 0.25
    std that is correct at cap 1 m/s underflows to exactly zero gradient at cap
    5. ``k`` is replaced per env by the x band's adaptive coefficient once the
    curriculum publishes one.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    return torch.exp(
        -_percmd_axis_err2(
            env, "x", cmd_x, asset.data.root_link_lin_vel_b[:, 0],
            k, std_min, std_max,
        )
    )


def track_lin_vel_y_percmd_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-command-std variant of :func:`track_lin_vel_y_exp` (lateral axis).

    Same construction as :func:`track_lin_vel_x_percmd_exp` on the y axis, with
    its own band coefficient (``_xt_speed_stdk_y``). ``std_max`` defaults TIGHTER
    than the x kernel's: the lateral envelope is much narrower, and a y std
    allowed to grow to 1.5 makes lateral drift during a fast straight run
    essentially free.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_y = env.command_manager.get_command(command_name)[:, 1]
    return torch.exp(
        -_percmd_axis_err2(
            env, "y", cmd_y, asset.data.root_link_lin_vel_b[:, 1],
            k, std_min, std_max,
        )
    )


# --- Effort / power terms --------------------------------------------------
# Three SEPARATE physical objectives, kept distinct (do not merge):
#   joint_torques        = sum(tau^2), resistive / I^2R (defined elsewhere)
#   mechanical_power_pos = sum(max(0, tau*w)), battery drain. Non-regen: braking
#       is free, its heat is already in the tau^2 term. Signed tau*w assumes
#       regen and is gameable; |tau*w| double-counts braking.
#   torque_reserve       = bounded per-joint DIRECTIONAL utilization SHOULDER,
#       keeping a capability/thermal margin below the actuator's torque-speed
#       clip. NOT a log barrier: that blows up near u=1, and post-clip torque
#       sits AT the limit constantly, where the reward manager's zeroing of
#       non-finite values would make u=1 free.
def mechanical_power_pos(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """sum(max(0, tau * joint_vel)) over joints -- positive mechanical work."""
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.clamp(tau * w, min=0.0).sum(dim=1)


def mechanical_cot(
    env: "ManagerBasedRlEnv",
    command_name: str,
    mass_kg: float = 22.9,
    min_speed: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Cost-of-transport-shaped energy term, normalised by the COMMANDED speed.

    ``sum_j max(0, tau_j * qdot_j) / (m * g * max(|v_cmd_xy|, min_speed))`` over
    the selected joints (all 16 by default, wheels included). The PS scores
    CoT = P / (m g v); dividing by the commanded (not measured) speed charges
    wasted power without making a fast command itself expensive, and gives the
    policy no incentive to under-track to lower the denominator.
    """
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids]
    power = torch.clamp(tau * w, min=0.0).sum(dim=1)
    v_cmd = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return power / (mass_kg * 9.81 * torch.clamp(v_cmd, min=min_speed))


def cot_efficiency(
    env: "ManagerBasedRlEnv",
    command_name: str,
    mass_kg: float = 22.9,
    min_speed: float = 0.5,
    cot_scale: float = 0.4,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 1.6,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Bounded, tracking-gated efficiency BONUS (replaces :func:`mechanical_cot`).

        P     = sum_16 |tau_j * qdot_j|            (xTerra's eval power, braking included)
        CoT   = P / (m g max(|v_cmd_xy|, min_speed))
        r     = K_track * exp(-CoT / cot_scale)
        K_track = exp(-|v_xy - v_cmd_xy|^2 / std^2),  std = clip(k |v_cmd_xy|, std_min, std_max)

    Bounded exp form after Liang et al. (AER, ICRA 2025). The tracking gate is
    what keeps it from trading speed for energy: the linear penalty could
    always be lowered by going slower (it cost 3.55 -> 3.08 m/s top speed);
    here going slower lowers ``K_track`` and with it the whole bonus, so the
    only way to earn more is to track AND spend less. ``P`` uses the absolute
    power because that is what xTerra's evaluator scores (eval_policy_dhav1w:
    ``sum |tau * jvel|``). In [0, 1].
    """
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids]
    power = torch.abs(tau * w).sum(dim=1)
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    v_cmd = torch.norm(cmd_xy, dim=1)
    cot = power / (mass_kg * 9.81 * torch.clamp(v_cmd, min=min_speed))
    std = torch.clamp(k * v_cmd, min=std_min, max=std_max)
    err2 = torch.sum(torch.square(asset.data.root_link_lin_vel_b[:, :2] - cmd_xy), dim=1)
    return torch.exp(-err2 / torch.square(std)) * torch.exp(-cot / cot_scale)


def wheel_stumble(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    ratio: float = 4.0,
    force_threshold: float = 10.0,
) -> torch.Tensor:
    """Number of wheels pressed into a FACE: ``|F_xy| > ratio * |F_z|``, ``|F| > thr``.

    The stumble indicator of MARG (arXiv 2509.20036, ratio 4) and ULC
    (arXiv 2507.06905, ratio 5). Rolling, braking and turning load a wheel
    mostly vertically; a force that is ``ratio`` times more horizontal than
    vertical is the wheel scraping a riser instead of lifting over it. Pairs
    with ``lift_limb_on_face_contact`` (the carrot for the same event).
    """
    contact: ContactSensor = env.scene[sensor_name]
    f = contact.data.force  # [B, N, 3] world
    assert f is not None
    f_xy = torch.norm(f[..., :2], dim=-1)
    f_z = torch.abs(f[..., 2])
    hit = (torch.norm(f, dim=-1) > force_threshold) & (f_xy > ratio * f_z)
    return hit.float().sum(dim=1)


def contact_count(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    """Number of the sensor's primaries currently in contact (``found``)."""
    contact: ContactSensor = env.scene[sensor_name]
    found = contact.data.found
    assert found is not None
    return (found > 0).float().sum(dim=1)



# --------------------------------------------------------------------------- #
# Riser trigger: stair stepping (Phase3 stage 3)                              #
# --------------------------------------------------------------------------- #
# A per-wheel flag, computed once per env step and cached on the env, that says
# "this wheel is up against a riser". Rolling on the ground loads a wheel
# mostly vertically; a riser pushes it back horizontally, so a horizontal-
# dominant contact force (> ``force_threshold``, horizontal > vertical) is the
# trigger -- taken over 3 consecutive steps and only while the robot is
# STALLED (projected speed below ``stall_frac`` of the command): braking and
# cornering on flat ground also load a wheel horizontally for a step or two
# (measured: 3.3 % of flat contact samples beat a 1:1 ratio), and with a 0.5 s
# hold that alone flagged 29 % of flat driving. The flag holds for ``hold_s``
# after the last face contact, or until the wheel lands on ground higher than
# where it was flagged (it made the step). Within a pair (front FL/FR, rear RL/RR) the
# flagged wheel with the larger face force is the one allowed to lift; its
# partner is allowed only after the leader has landed (CTBC, arXiv 2509.02986).
# The policy never sees any of this: it exists only inside the rewards.
_RISER_PAIRS = ((0, 1), (2, 3))   # wheel order in the contact sensor: FL, FR, RL, RR


def riser_state(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    force_threshold: float = 15.0,
    hold_s: float = 0.5,
    landed_rise: float = 0.03,
    ratio: float = 1.5,
    trigger_steps: int = 3,
    command_name: str = "twist",
    stall_frac: float = 0.7,
    command_threshold: float = 0.1,
) -> dict:
    """Per-wheel riser flags for this step (cached: later callers reuse it).

    Returns ``face`` (in horizontal-dominant contact now), ``latch`` (flagged),
    ``eligible`` (flagged and allowed to lift), ``face_t`` (seconds of
    continuous face contact), ``f_h`` (horizontal force), ``limb_vz`` (axle z
    velocity relative to the base), ``in_air``, ``air`` (current air time),
    all ``[B, 4]``.
    """
    step = int(env.common_step_counter)
    cache = getattr(env, "_xt_riser", None)
    if cache is not None and cache.get("step") == step and cache.get("n") == env.num_envs:
        return cache
    contact: ContactSensor = env.scene[sensor_name]
    asset: Entity = env.scene[asset_cfg.name]
    f = contact.data.force
    air = contact.data.current_air_time
    assert f is not None and air is not None
    B, dev, dt = env.num_envs, env.device, env.step_dt
    f_h = torch.norm(f[..., :2], dim=-1)
    f_v = torch.abs(f[..., 2])
    face = (f_h > force_threshold) & (f_h > ratio * f_v)
    in_air = air > 0.0
    cmd = env.command_manager.get_command(command_name)
    cmd_xy = cmd[:, :2]
    cmd_n = torch.norm(cmd_xy, dim=1)
    projected = torch.sum(asset.data.root_link_lin_vel_b[:, :2] * cmd_xy, dim=1) / cmd_n.clamp(min=1e-3)
    stalled = (cmd_n > command_threshold) & (projected < stall_frac * cmd_n)
    wheel_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
    limb_vz = (asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 2]
               - asset.data.root_link_lin_vel_w[:, 2:3])

    prev = cache if (cache is not None and cache.get("n") == B) else None
    timer = prev["timer"].clone() if prev else torch.zeros(B, 4, device=dev)
    z0 = prev["z0"].clone() if prev else torch.zeros(B, 4, device=dev)
    face_t = prev["face_t"].clone() if prev else torch.zeros(B, 4, device=dev)
    lead = prev["lead"].clone() if prev else torch.full((B, 2), -1, device=dev, dtype=torch.long)
    streak = prev["streak"].clone() if prev else torch.zeros(B, 4, device=dev, dtype=torch.long)

    fresh = env.episode_length_buf <= 1
    timer[fresh] = 0.0
    face_t[fresh] = 0.0
    lead[fresh] = -1
    streak[fresh] = 0

    streak = torch.where(face, streak + 1, torch.zeros_like(streak))
    trigger = (streak >= trigger_steps) & stalled.unsqueeze(1)
    newly = trigger & (timer <= 0.0)
    z0 = torch.where(newly, wheel_z, z0)
    # Once flagged, any face contact keeps the flag alive; flagging needs the trigger.
    refresh = trigger | (face & (timer > 0.0))
    timer = torch.where(refresh, torch.full_like(timer, hold_s), torch.clamp(timer - dt, min=0.0))
    # Landed higher than where it was flagged: the step is made, clear the flag.
    made = (timer > 0.0) & ~in_air & ~face & (wheel_z > z0 + landed_rise)
    timer = torch.where(made, torch.zeros_like(timer), timer)
    latch = timer > 0.0
    face_t = torch.where(face, face_t + dt, torch.zeros_like(face_t))

    eligible = torch.zeros_like(latch)
    for k, (a, b) in enumerate(_RISER_PAIRS):
        la, lb = latch[:, a], latch[:, b]
        cur = lead[:, k]
        # The leader is done once its flag clears (landed higher or timed out).
        cur = torch.where((cur == a) & ~la, torch.full_like(cur, -1), cur)
        cur = torch.where((cur == b) & ~lb, torch.full_like(cur, -1), cur)
        pick_a = (cur < 0) & la & (~lb | (f_h[:, a] >= f_h[:, b]))
        pick_b = (cur < 0) & lb & ~pick_a
        cur = torch.where(pick_a, torch.full_like(cur, a), cur)
        cur = torch.where(pick_b, torch.full_like(cur, b), cur)
        lead[:, k] = cur
        eligible[:, a] = la & (cur == a)
        eligible[:, b] = lb & (cur == b)

    cache = {"step": step, "n": B, "timer": timer, "z0": z0, "face_t": face_t, "lead": lead,
             "streak": streak, "face": face, "latch": latch, "eligible": eligible, "f_h": f_h,
             "limb_vz": limb_vz, "in_air": in_air, "air": air}
    env._xt_riser = cache
    return cache


def riser_any(env: ManagerBasedRlEnv) -> torch.Tensor:
    """``[B]`` bool: any wheel flagged, from the latest riser_state (zeros before the first)."""
    cache = getattr(env, "_xt_riser", None)
    if cache is None or cache.get("n") != env.num_envs:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return cache["latch"].any(dim=1)


def stance_symmetry(
    env: ManagerBasedRlEnv,
    command_name: str,
    max_cmd: float = 0.3,
    fade_v0: float | None = None,
    fade_v1: float = 4.2,
) -> torch.Tensor:
    """L1 left/right mismatch of the raw leg targets (hip sign mirrored, thigh and
    calf equal) for (near-)straight commands (|vy_cmd|, |wz_cmd| <= ``max_cmd``)
    while no riser is flagged. Wheels are exempt: a wheel differential is how a
    yaw disturbance is countered. model_7299 held a lopsided rear stance
    (thigh RL -1.0 vs RR -0.53 raw) that is yaw-neutral in MuJoCo-Warp but turns
    left in MuJoCo; this removes the cause, ``constant_yaw_moment`` teaches the
    correction.

    ``fade_v0`` (None = off): scale by ``1 - speed_gate(fade_v0, fade_v1)``. A
    trot moves FL with RR and FR with RL, so per step the left and right legs of
    each pair are half a stride apart: the mismatch is the gait itself, not a
    lopsided stance (SprintTrotWide model_16200: -1.10 /s above 4.2 m/s)."""
    a = env.action_manager.action
    mirror = torch.tensor([-1.0, 1.0, 1.0], device=a.device)
    err = (a[:, 0:3] - a[:, 4:7] * mirror).abs().sum(dim=1) + (a[:, 8:11] - a[:, 12:15] * mirror).abs().sum(dim=1)
    cmd = env.command_manager.get_command(command_name)
    straight = (cmd[:, 1].abs() <= max_cmd) & (cmd[:, 2].abs() <= max_cmd)
    out = err * straight.float() * (~riser_any(env)).float()
    if fade_v0 is not None:
        out = out * (1.0 - speed_gate(env, command_name, fade_v0, fade_v1))
    return out


def riser_lift(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    swing_max_s: float = 0.4,
    lift_vel_gain: float = 0.5,
    max_lift_rate: float = 0.5,
    force_threshold: float = 10.0,
    hold_s: float = 0.5,
) -> torch.Tensor:
    """Pay a flagged, ELIGIBLE wheel for a real swing: 1 per step while airborne
    (for up to ``swing_max_s``) plus ``lift_vel_gain`` x its upward speed relative
    to the base. Replaces ``lift_limb_on_face_contact``: one wheel per pair at a
    time, and the swing itself is paid, not just the first upward twitch."""
    st = riser_state(env, sensor_name, asset_cfg, force_threshold, hold_s)
    el = st["eligible"]
    swing = el & st["in_air"] & (st["air"] <= swing_max_s)
    lift = torch.clamp(st["limb_vz"], min=0.0, max=max_lift_rate) / max_lift_rate
    return (swing.float() + lift_vel_gain * el.float() * lift).sum(dim=1)


def riser_push(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    push_s: float = 0.3,
    lift_vel: float = 0.05,
    force_threshold: float = 10.0,
    hold_s: float = 0.5,
) -> torch.Tensor:
    """Number of wheels that have been pressing on a riser for more than
    ``push_s`` without lifting. Replaces ``wheel_stumble``: a brief face
    contact (the trigger) is free, sustained pushing is charged."""
    st = riser_state(env, sensor_name, asset_cfg, force_threshold, hold_s)
    pushing = st["latch"] & st["face"] & (st["face_t"] > push_s) & (st["limb_vz"] < lift_vel)
    return pushing.float().sum(dim=1)


def pair_double_lift(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    min_air_s: float = 0.03,
    force_threshold: float = 10.0,
    hold_s: float = 0.5,
) -> torch.Tensor:
    """Both wheels of a pair (front or rear) airborne together while a riser is
    flagged: the hop. Zero whenever no wheel is flagged."""
    st = riser_state(env, sensor_name, asset_cfg, force_threshold, hold_s)
    air = st["air"]
    both = sum(((air[:, a] > min_air_s) & (air[:, b] > min_air_s)).float() for a, b in _RISER_PAIRS)
    return both * st["latch"].any(dim=1).float()


def terrain_rise(
    env: ManagerBasedRlEnv,
    height_sensor_name: str,
    h_ref: float = 0.10,
    max_rise: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Rate at which the GROUND under the base rises, in risers of ``h_ref`` per
    second, while a riser is flagged. Ground height = base z - terrain
    clearance (the ``base_clearance`` sensor), so a hop -- which changes the
    clearance, not the ground -- pays nothing; only getting the body onto the
    next tread does. Weight w pays w per ``h_ref`` climbed, whatever the speed.
    Gated on the riser flag so slopes (vertical wheel loads, never flagged)
    earn nothing."""
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[height_sensor_name]
    ground = asset.data.root_link_pos_w[:, 2] - sensor.data.heights.mean(dim=1)
    prev = getattr(env, "_xt_ground_z", None)
    if prev is None or prev.shape[0] != env.num_envs:
        prev = ground.clone()
    fresh = env.episode_length_buf <= 1
    prev = torch.where(fresh, ground, prev)
    rise = torch.clamp(ground - prev, min=0.0, max=max_rise)
    env._xt_ground_z = ground.clone()
    return rise / env.step_dt / h_ref * riser_any(env).float()


def heading_hold(
    env: ManagerBasedRlEnv,
    command_name: str,
    max_err: float = 0.5,
    max_yaw_cmd: float = 0.35,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """|heading - commanded heading|, clipped, for (near-)straight commands
    (|wz_cmd| <= ``max_yaw_cmd``); the commanded heading integrates the small
    commanded yaw rate from the last resample. Turning away from a riser and
    driving on is then charged for as long as the heading is wrong -- what the
    driver does on the dash. Envs commanded to turn faster are exempt: with an
    integrated reference, ordinary yaw-tracking lag (~25 %) piled up ~1 rad per
    segment and the first Stage 3 run yanked the robot round at speed
    (flat falls 0.05 -> 0.34 within 20 iterations). Resets at every resample."""
    asset: Entity = env.scene[asset_cfg.name]
    yaw = asset.data.heading_w
    term = env.command_manager.get_term(command_name)
    wz = env.command_manager.get_command(command_name)[:, 2]
    ref = getattr(env, "_xt_heading_ref", None)
    if ref is None or ref.shape[0] != env.num_envs:
        ref = yaw.clone()
    since = getattr(term, "time_since_resample", None)
    fresh = env.episode_length_buf <= 1
    if since is not None:
        fresh = fresh | (since <= env.step_dt * 0.5)
    ref = torch.where(fresh, yaw, ref + wz * env.step_dt)
    env._xt_heading_ref = ref
    err = torch.atan2(torch.sin(yaw - ref), torch.cos(yaw - ref)).abs()
    return torch.clamp(err, max=max_err) * (wz.abs() <= max_yaw_cmd).float()


def wheel_slip(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    wheel_radius: float = 0.086,
    contact_force: float = 1.0,
    max_slip: float = 5.0,
    lateral_only: bool = False,
) -> torch.Tensor:
    """Wheel slip on the ground: sum over wheels in contact of

        slip = sqrt((v_fwd - omega * R)^2 + v_lat^2)

    with the axle site's velocity expressed in the base frame (v_fwd along base
    x, v_lat along the wheel axis, base y) and omega the wheel joint speed
    (positive = rolling forward). Zero for clean rolling; positive for wheel
    spin, skid and sideways scrub.

    Replaces ``go2_parity_rewards.feet_slide`` for this robot: that term sums the
    contact SITE speed, which for a legged foot is slip but for a wheel axle is
    the vehicle speed -- it penalised driving fast. Site and wheel orders must
    match (FL, FR, RL, RR); ``max_slip`` bounds each wheel's contribution [m/s].

    ``lateral_only=True`` charges only ``|v_lat|`` (sideways scrub). The
    longitudinal mismatch ``v_fwd - omega*R`` is also how leg-assisted
    propulsion shows up (legs pushing the body faster than the wheels roll);
    charging it removed that gait and cost ~0.5 m/s of top speed.
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[site_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    assert fh is not None
    in_contact = torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > contact_force  # [B, W]
    v_w = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :]  # [B, W, 3]
    B, W, _ = v_w.shape
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(B, W, 4)
    v_b = quat_apply_inverse(quat.reshape(-1, 4), v_w.reshape(-1, 3)).view(B, W, 3)
    omega = asset.data.joint_vel[:, wheel_cfg.joint_ids]  # [B, W]
    if lateral_only:
        slip = torch.abs(v_b[..., 1])
    else:
        slip = torch.sqrt(
            torch.square(v_b[..., 0] - omega * wheel_radius) + torch.square(v_b[..., 1])
        )
    slip = torch.clamp(slip, max=max_slip)
    return torch.sum(slip * in_contact.float(), dim=1)


def lateral_trot_sync(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    std: float = 0.1,
    max_err: float = 0.2,
    vy_threshold: float = 0.15,
) -> torch.Tensor:
    """Diagonal-trot guidance, active only under a lateral command.

    Same kernel as ``go2_parity_rewards.GaitReward`` (clock-free): diagonal
    pairs FL-RR and FR-RL synchronised in air/contact time, the two pairs
    anti-synchronised. Fixed-axis wheels cannot roll sideways, so lateral motion
    needs a stepping gait; end-to-end RL without guidance never found one.
    Wheel order in the contact sensor: FL, FR, RL, RR.
    """
    vy = env.command_manager.get_command(command_name)[:, 1].abs()
    return _diagonal_trot_kernel(env.scene[sensor_name], std, max_err) * (vy > vy_threshold).float()


def _diagonal_trot_kernel(contact: ContactSensor, std: float, max_err: float) -> torch.Tensor:
    """``[B]`` in [0, 1]: diagonal pairs FL-RR and FR-RL synchronised in air and
    contact time, the two pairs anti-synchronised (``GaitReward`` kernel,
    clock-free). Wheel order in the contact sensor: FL, FR, RL, RR."""
    air = contact.data.current_air_time
    con = contact.data.current_contact_time
    assert air is not None and con is not None
    m2 = max_err ** 2

    def _sync(a, b):
        e = (torch.clip(torch.square(air[:, a] - air[:, b]), max=m2)
             + torch.clip(torch.square(con[:, a] - con[:, b]), max=m2))
        return torch.exp(-e / std)

    def _async(a, b):
        e = (torch.clip(torch.square(air[:, a] - con[:, b]), max=m2)
             + torch.clip(torch.square(con[:, a] - air[:, b]), max=m2))
        return torch.exp(-e / std)

    sync = _sync(0, 3) * _sync(1, 2)
    asyncr = _async(0, 1) * _async(3, 2) * _async(0, 2) * _async(1, 3)
    return sync * asyncr


def _reserve_bounds(env, asset, joint_ids):
    """Per-joint (velocity_limit, effort_limit) [static, cached] for the DcMotor
    torque-speed curve, mapped to ``joint_ids`` order. Returns (v_nl[J], eff[J])."""
    cache = getattr(env, "_xt_reserve_bounds", None)
    key = tuple(joint_ids) if not isinstance(joint_ids, slice) else "all"
    if cache is not None and cache[0] == key:
        return cache[1], cache[2]
    n = asset.data.qfrc_actuator.shape[1]
    vnl = torch.zeros(n, device=env.device)
    eff = torch.ones(n, device=env.device)
    for a in asset.actuators:  # each DcMotorActuator group
        for jid in a.target_ids:
            vnl[jid] = float(a.cfg.velocity_limit)
            eff[jid] = float(a.cfg.effort_limit)
    idx = torch.arange(n, device=env.device) if key == "all" else torch.tensor(
        joint_ids, device=env.device
    )
    vnl, eff = vnl[idx], eff[idx]
    env._xt_reserve_bounds = (key, vnl, eff)
    return vnl, eff


def torque_reserve(
    env: "ManagerBasedRlEnv",
    u0: float = 0.90,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Bounded per-joint directional torque-utilization shoulder.

    u_i = clip(|tau_i| / B_i, 0, 1) with the DIRECTIONAL bound matching mjlab's
    ``dc_motor_clip``: MOTORING (tau,w same sign) -> B = sat*(1-|w|/w_nl) capped
    at effort_limit; BRAKING (opposite sign) -> B = effort_limit (the clip lets
    braking torque reach the full limit). Shoulder b_i = (max(u_i-u0,0)/(1-u0))^2
    summed over joints -> 0 below u0, 1 at saturation. Bounded (not a barrier) so
    legitimate high-effort bursts (u~0.95-1.0, e.g. an 18 cm step) stay available.
    Reads runtime (DR'd) saturation from the actuators.
    """
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    tau = asset.data.qfrc_actuator[:, jids]
    w = asset.data.joint_vel[:, jids]
    vnl, eff = _reserve_bounds(env, asset, jids)
    # runtime saturation per joint (DR'd), mapped to jids order
    n = asset.data.qfrc_actuator.shape[1]
    sat = torch.empty(tau.shape[0], n, device=env.device)
    for a in asset.actuators:
        sat[:, list(a.target_ids)] = a.saturation_effort
    sat = sat if (isinstance(jids, slice)) else sat[:, jids]
    motoring = (tau * w) > 0
    b_motor = torch.minimum(sat * (1.0 - w.abs() / vnl), eff).clamp(min=1e-3)
    bound = torch.where(motoring, b_motor, eff)
    u = (tau.abs() / (bound + 1e-6)).clamp(0.0, 1.0)
    shoulder = ((u - u0).clamp(min=0.0) / (1.0 - u0)) ** 2
    return shoulder.sum(dim=1)


def joint_velocity_reserve(
    env: "ManagerBasedRlEnv",
    u0: float = 0.85,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    max_excess: float | None = None,
) -> torch.Tensor:
    """Soft per-joint speed-limit shoulder against each actuator's OWN no-load
    speed. The velocity twin of :func:`torque_reserve`, sharing its
    ``_reserve_bounds`` cache and its shoulder shape.

    ``u_i = |w_i| / w_nl,i`` then ``s_i = (max(0, u_i - u0) / (1 - u0))^2``,
    summed over joints: exactly 0 below ``u0``, exactly 1 at the no-load speed.

    PER-JOINT, not a scalar bar. dhav1w's three actuator groups span 11.195
    (calf), 22.39 (hip/thigh) and 73.0 rad/s (wheel), so a single ``vel_limit``
    would be wrong by up to 6.5x. The limits come from ``a.cfg.velocity_limit``
    on each ``DcMotorActuatorCfg``, so the term follows an actuator retune
    without a config edit.

    NORMALISED on purpose: ``u`` is dimensionless, so every joint enters the sum
    on the same scale. A raw-rad/s form would let the wheel dominate by unit
    magnitude alone and never reach the CALF -- the tightest joint, at half motor
    speed through its 2:1 reduction.

    ``u0`` is where the ACTUATOR runs out, not a style knob: under the DcMotor
    law ``tau_max(w) = sat * (1 - |w| / w_nl)``, at ``u = 0.85`` only 15% of
    stall torque is still deliverable. The priced quantity is torque AUTHORITY
    headroom, not speed for its own sake.

    Quadratic in the excess, so the gradient is zero AT the knee and grows
    smoothly past it (a term whose gradient jumps to a constant at its threshold
    chatters there).

    ``max_excess`` clamps the normalised excess before squaring (the same
    excess-before-squaring shape as ``max_error``/``max_excess`` elsewhere, so it
    is wired through ``_clamp_unbounded_penalties`` rather than set here).
    Required in practice: ``|w|`` is NOT bounded by ``w_nl`` -- a back-driven
    joint can be pushed past it -- so the raw shoulder is an unbounded square.
    """
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    w = asset.data.joint_vel[:, jids]
    vnl, _ = _reserve_bounds(env, asset, jids)
    u = w.abs() / vnl.clamp(min=1e-6)
    excess = ((u - u0) / (1.0 - u0)).clamp(min=0.0)
    if max_excess is not None:
        excess = excess.clamp(max=max_excess)
    return torch.square(excess).sum(dim=1)


def _stand_scale(env, twist_command_name, threshold, scale):
    """Multiplier that raises a posture penalty when the robot is commanded to
    STAND. 1.0 while moving, ``scale`` at standstill.

    Posture terms are deliberately weak on stairs (climbing needs vertical
    excursion and body pitch), but that only holds WHILE MOVING: at zero command
    there is nothing to climb and the weak weight reopens the crouch a stronger
    weight was derived to close. Measured at zero command on flat: the robot
    stands at 0.283 m against a 0.3987 m nominal with mean |q - q_default| =
    0.307 rad, while base_height charges only -0.014 against
    joint_pos_penalty's -0.376.
    """
    if scale == 1.0 or twist_command_name is None:
        return 1.0
    cmd = torch.norm(env.command_manager.get_command(twist_command_name), dim=1)
    return torch.where(
        cmd <= threshold,
        torch.full_like(cmd, float(scale)),
        torch.ones_like(cmd),
    )


def base_height_command(
    env: ManagerBasedRlEnv,
    command_name: str,
    height_sensor_name: str | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    twist_command_name: str | None = None,
    stand_scale: float = 1.0,
    stand_threshold: float = 0.1,
    max_error: float | None = None,
    over_height_gain: float = 0.0,
) -> torch.Tensor:
    """Penalize height error against the COMMANDED base height, upright-gated.

    The per-env target is ``command[:, 0]`` of a ``UniformBasePoseCommand``.
    Terrain-relative clearance comes from a ``TerrainHeightSensor`` framed on the
    base (``frame_z − hit_z``, mean over rays); ``height_sensor_name=None`` uses
    absolute world z, exact on flat ground.

    ``max_error`` clamps |height - target| before squaring, bounding the term at
    ``max_error^2``. Unclamped this is an unbounded square and was the
    second-worst tail in the set: mean -0.0245 against a -6.3765 worst single
    step, a 260x ratio. A -6.38 step implies a 1.13 m height error -- the base in
    a pit or inverted, not a tracking error the policy can act on. Below the cap
    the gradient is untouched, the same shape as ``lin_vel_z_l2(max_vel=...)``.

    ``over_height_gain`` adds a ONE-SIDED LINEAR term on positive error --
    ``err^2 + gain * max(0, err)`` -- so riding ABOVE the commanded height has a
    non-vanishing gradient at zero. A pure quadratic at weight -5.0 makes the
    first few centimetres of upward drift nearly free (7 cm costs -0.025/step,
    which IS this term's measured mean), and that dead zone is what lets
    ``foot_clearance`` (-10.0, moving-gated) buy ride height: it reads SWING axle
    height above terrain in world, so raising the trunk lifts every swing axle
    one-for-one and permanently.

    ONE-SIDED on purpose: a symmetric linear term would tax the DOWNWARD
    excursions this term was deliberately loosened for. Crouching and climbing
    dips keep their price exactly; only standing tall gets more expensive.
    Default 0.0 reproduces the previous shape bit-for-bit.
    """
    asset: Entity = env.scene[asset_cfg.name]
    # The base-pose command is a DEVIATION from the nominal height: target =
    # nominal + command, with the nominal on the command term's cfg
    # (default_height). A 0-centered deviation command is robot-agnostic and
    # deploy-intuitive.
    nominal = env.command_manager.get_term(command_name).cfg.default_height
    target_height = nominal + env.command_manager.get_command(command_name)[:, 0]
    if height_sensor_name is not None:
        sensor = env.scene[height_sensor_name]
        height = sensor.data.heights.mean(dim=1)
    else:
        height = asset.data.root_link_pos_w[:, 2]
    err = height - target_height
    if max_error is not None:
        err = torch.clamp(err, -max_error, max_error)
    reward = torch.square(err)
    if over_height_gain > 0.0:
        # err is already clamped, so this is bounded by gain * max_error.
        reward = reward + over_height_gain * err.clamp(min=0.0)
    reward = reward * (
        torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    )
    return (reward) * _stand_scale(
        env, twist_command_name, stand_threshold, stand_scale
    )


def track_lin_vel_x_exp(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """exp(-(cmd_x - v_x_b)^2 / std^2). Forward (base-x) axis only.

    Per-axis split of :func:`go2_parity_rewards.track_lin_vel_xy_exp`: the
    combined xy kernel ``exp(-(e_x^2 + e_y^2)/std^2)`` couples the axes, so a
    large error on one suppresses the gradient on the other. Pair each half with
    half the original combined weight to keep the max reward.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    err = torch.square(command[:, 0] - asset.data.root_link_lin_vel_b[:, 0])
    return torch.exp(-err / std**2)


def track_lin_vel_x_lin(
    env: ManagerBasedRlEnv,
    scale: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``clamp(1 − |cmd_x − v_x_b| / scale, 0, 1)``. Forward (base-x) axis only.

    Linear-kernel alternative to :func:`track_lin_vel_x_exp` for when the exp
    kernel's vanishing tail is the problem (at std 0.25 an error of 3 m/s
    underflows fp32 to EXACTLY zero, so a command far outside the policy's
    current ability teaches nothing). Constant gradient ``1/scale`` everywhere
    inside its support, so a 4 m/s error pulls exactly as hard as a 0.4 m/s one.
    Output is ``[0, 1]``, matching the exp kernel's range — weights transfer.

    ``scale`` sets the support, not the sharpness: pick it >= the widest
    commanded ``|v_x|`` (e.g. 5.0 for a ``lin_vel_x`` envelope of (−2, 5)) for
    gradient across the WHOLE envelope with no dead zone. The tradeoff is no
    extra pull toward precision as the error shrinks, so this tracks a command
    band uniformly; pair it with a tight exp term to get both.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    err = torch.abs(command[:, 0] - asset.data.root_link_lin_vel_b[:, 0])
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


def track_lin_vel_y_exp(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """exp(-(cmd_y - v_y_b)^2 / std^2). Lateral (base-y) axis only.

    See :func:`track_lin_vel_x_exp` for the rationale behind the per-axis split.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    err = torch.square(command[:, 1] - asset.data.root_link_lin_vel_b[:, 1])
    return torch.exp(-err / std**2)


def track_lin_vel_y_lin(
    env: ManagerBasedRlEnv,
    scale: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``clamp(1 − |cmd_y − v_y_b| / scale, 0, 1)``. Lateral (base-y) axis only.

    Lateral counterpart of :func:`track_lin_vel_x_lin` — see it for the full
    rationale.

    ``scale`` must be sized to the LATERAL envelope, typically a third of the
    forward one. Reusing x's scale makes the term nearly flat over the entire y
    range (at scale 5.0 the worst reachable y error costs a fraction of the
    reward and lateral drift becomes almost free) — the same defect an over-wide
    ``std_max`` produces in the exp kernels.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    err = torch.abs(command[:, 1] - asset.data.root_link_lin_vel_b[:, 1])
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


def track_ang_vel_z_lin(
    env: ManagerBasedRlEnv,
    scale: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``clamp(1 − |cmd_wz − w_z_b| / scale, 0, 1)``. Yaw-rate axis.

    Yaw counterpart of :func:`track_lin_vel_x_lin`. The narrow exp kernel alone
    gives a non-turning policy ~exp(-16) at a 1 rad/s command -- no gradient --
    so yaw was never learned; this term pulls with constant slope ``1/scale``
    over the whole commanded range.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    err = torch.abs(command[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


def joint_mirror(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    mirror_joints: list[list[str]],
    relative_to_default: bool = False,
) -> torch.Tensor:
    """Penalise asymmetry between paired joints, gated by uprightness.

    Mean over pairs of the L2 difference of matched joint positions, scaled by
    ``clamp(−proj_grav_z, 0, 0.7)/0.7``.

    ``relative_to_default=True`` compares DEVIATIONS from the default joint
    positions instead of raw positions. Required when the default pose is itself
    asymmetric across the mirrored pairs (e.g. front thighs resting at 0.65 rad
    against 1.0 rad rear): the deviation form scores the rest pose as perfectly
    symmetric and penalises only asymmetric MOTION about it.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cache = getattr(env, "_xt_min_joint_mirror_cache", None)
    if cache is None:
        cache = [
            [asset.find_joints(name)[0] for name in pair] for pair in mirror_joints
        ]
        env._xt_min_joint_mirror_cache = cache

    if relative_to_default:
        joint_pos = asset.data.joint_pos - asset.data.default_joint_pos
    else:
        joint_pos = asset.data.joint_pos

    reward = torch.zeros(env.num_envs, device=env.device)
    for pair in cache:
        diff = torch.sum(
            torch.square(joint_pos[:, pair[0]] - joint_pos[:, pair[1]]),
            dim=-1,
        )
        reward = reward + diff
    if len(mirror_joints) > 0:
        reward = reward / float(len(mirror_joints))
    reward = reward * (
        torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    )
    return reward


def orientation_command_terrain_relative(
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    max_slope_deg: float = 40.0,
    pitch_up_scale: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    twist_command_name: str | None = None,
    stand_scale: float = 1.0,
    stand_threshold: float = 0.1,
) -> torch.Tensor:
    """Pose-attitude penalty with the commanded pitch/roll interpreted as an
    offset from the LOCAL TERRAIN PLANE instead of from gravity.

    Mechanism: substitute the (tilt-clamped) local ground normal for gravity --
    ``g_rel_b = R_base^T · (−n̂)`` -- and evaluate the ordinary
    :func:`orientation_command` target formula on it. With the trunk parallel to
    the terrain plane ``g_rel_b = (0,0,−1)`` regardless of yaw, so a
    level-commanded robot is rewarded for slope-parallel posture; on flat ground
    ``n̂ = ẑ`` and the term reduces EXACTLY to :func:`orientation_command`. The
    normal's tilt is clamped to ``max_slope_deg`` so a stair riser or scan
    discontinuity cannot demand a near-vertical trunk.

    ``pitch_up_scale`` (EXPERIMENTAL) scales the PITCH error only when the nose
    is ABOVE the commanded attitude, leaving nose-down at full weight; 1.0 is the
    symmetric default. This term is what stops the robot rearing to climb: it
    charges -0.250 at -30 deg and -0.500 at -45 deg regardless of direction,
    against stall carrots capped at +0.3, so the reward-optimal pitch when
    stalled at a step is only -13.5 deg (-24.5 deg with limb contact) -- never
    the -30..-45 a tall riser needs. At scale 0.3 those optima move to -22.5 and
    -32 deg. The risk is a robot riding permanently nose-up on flat ground, where
    the symmetric term was doing a real job; revert to 1.0 if overall orientation
    tracking regresses.

    Notes:

    * The COMMAND term still samples and observes raw offsets -- composing the
      slope into the command would leak privileged terrain into the blind actor's
      obs. Only this (privileged, train-time) reward reads the terrain.
    * Stick-only. With a gravity-referenced target, staying level out-earned
      slope alignment by ~0.3/s on 26° stairs, so the
      ``slope_aligned_orientation`` carrot is expected to ride on top in the
      stair cfgs; dropping it made the net orientation incentive around steps
      negative and policies learned stair avoidance.
    * ``sensor_names=()`` (or a missing/failed normal) falls back to projected
      gravity, identical to the plain term.
    * The command term's ``error_orientation`` metric stays gravity-referenced
      (monitoring only; approximate on steep tiles).
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse

    from xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards import _ground_normal

    asset: Entity = env.scene[asset_cfg.name]
    normal = _ground_normal(env, sensor_names) if sensor_names else None
    if normal is None:
        g_rel = asset.data.projected_gravity_b
    else:
        # Clamp the normal's tilt to max_slope_deg (same construction as
        # slope_aligned_orientation): limit the horizontal gradient.
        import math as _math

        tan_max = _math.tan(_math.radians(max_slope_deg))
        nz = normal[:, 2].clamp(min=1e-3)
        grad = normal[:, :2] / nz.unsqueeze(1)
        gmag = torch.norm(grad, dim=1, keepdim=True).clamp(min=1e-6)
        grad = grad * (torch.clamp(gmag, max=tan_max) / gmag)
        clamped = torch.cat([grad, torch.ones_like(nz).unsqueeze(1)], dim=1)
        clamped = clamped / torch.norm(clamped, dim=1, keepdim=True)
        g_rel = quat_apply_inverse(asset.data.root_link_quat_w, -clamped)

    cmd = env.command_manager.get_command(command_name)
    pitch_cmd, roll_cmd = cmd[:, 1], cmd[:, 2]
    g_target_x = torch.sin(pitch_cmd)
    g_target_y = -torch.sin(roll_cmd) * torch.cos(pitch_cmd)
    err_x = g_rel[:, 0] - g_target_x
    if pitch_up_scale != 1.0:
        # projected_gravity_b[:,0] = sin(pitch) and the front pitching UP drives
        # it NEGATIVE, so err_x < 0 is "nose higher than commanded".
        err_x = torch.where(err_x < 0.0, err_x * math.sqrt(pitch_up_scale), err_x)
    return (torch.square(err_x) + torch.square(g_rel[:, 1] - g_target_y)) * _stand_scale(
        env, twist_command_name, stand_threshold, stand_scale
    )


# --------------------------------------------------------------------------- #
# StairRough additions                                                          #
# --------------------------------------------------------------------------- #
def orientation_command_slope_gated(
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_names: tuple[str, ...] = ("terrain_scan",),
    full_below_deg: float = 15.0,
    zero_above_deg: float = 35.0,
    min_gate: float = 0.2,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """:func:`orientation_command` gated DOWN as the local terrain steepens.

    The pose-attitude penalty is fully enforced where the local ground (from
    the terrain-scan normal) is flatter than ``full_below_deg``, and fades
    linearly to ``min_gate``x by ``zero_above_deg``. Rationale (StairRough):
    at 40 deg the ungated penalty (-2.5 * sin^2(40) ~ -1.03/s) outweighs the
    slope-alignment carrot ~25:1 and the policy fights the terrain with a
    level trunk; the commanded pose keeps full authority on its actual
    operating domain (flat/rough tiles) and yields where terrain must win.
    """
    from xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards import _ground_normal

    base = orientation_command(env, command_name, asset_cfg)
    normal = _ground_normal(env, sensor_names)
    if normal is None:
        return base
    slope_deg = torch.rad2deg(torch.acos(normal[:, 2].clamp(-1.0, 1.0)))
    gate = torch.clamp(
        (zero_above_deg - slope_deg) / (zero_above_deg - full_below_deg),
        min_gate,
        1.0,
    )
    return base * gate


def pitch_up_when_stalled_at_step(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    sensor_name: str = "front_limb_touch",
    command_threshold: float = 0.1,
    projected_velocity_threshold: float = 0.15,
    projected_velocity_frac: float | None = None,
    projected_velocity_min: float = 0.10,
    projected_velocity_max: float = 0.50,
    pitch_target_deg: float = -30.0,
    pitch_std: float = 0.5,
    horizontal_force_threshold: float = 10.0,
    horizontal_ratio: float = 1.0,
    upright_gravity_z: float = -0.5,
    limb_indices: tuple[int, ...] | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward rearing the nose up when stalled AGAINST a contacted step.

    Fires only when ALL of: commanded to move, NOT progressing along the command,
    a front limb is IN CONTACT with a riser face, and roughly upright. Then pays
    a Gaussian on pitching toward ``pitch_target_deg``
    (``projected_gravity_b[:,0] = sin(pitch)``; the front pitching up drives it
    negative).

    REACTIVE step gate: the blind policy cannot see terrain ahead, so this reads
    a contact sensor and detects a HORIZONTAL-DOMINANT front-limb force (a
    vertical riser pushes horizontally -- the same face test as
    :func:`go2_parity_rewards.lift_limb_on_face_contact`), a
    proprioceptively-grounded signal the blind policy can act on. A privileged
    look-ahead terrain scan instead trained an anticipatory pre-pitch the
    deployed robot has no way to reproduce (permanently OOD).

    ``limb_indices`` selects which ROWS of an all-limb contact sensor count as
    "front", so no dedicated front-only sensor is needed: ``(0, 1)`` against the
    shared four-limb sensor is equivalent to a two-geom front sensor carrying the
    same ``reduce="netforce"``. ``None`` uses every row of the named sensor.
    """
    import math as _math
    from mjlab.sensor import ContactSensor

    from xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards import stall_gate

    asset: Entity = env.scene[asset_cfg.name]
    stalled = stall_gate(
        env, asset, command_name, command_threshold, projected_velocity_threshold,
        projected_velocity_frac, projected_velocity_min, projected_velocity_max,
    )

    # Reactive step gate: a front limb pressed against a riser face registers a
    # horizontal-dominant contact force (||f_xy|| > ratio * |f_z|, above a
    # magnitude floor). ``.any`` over the front limbs = at least one on a face.
    contact: ContactSensor = env.scene[sensor_name]
    f = contact.data.force  # [B, N, 3] world
    assert f is not None
    if limb_indices is not None:
        f = f[:, list(limb_indices), :]
    f_horiz = torch.norm(f[..., :2], dim=-1)  # [B, N]
    f_vert = torch.abs(f[..., 2])
    face = (f_horiz > horizontal_force_threshold) & (
        f_horiz > horizontal_ratio * f_vert
    )
    step_contacted = face.any(dim=-1)  # [B]

    upright = asset.data.projected_gravity_b[:, 2] < upright_gravity_z
    gate = stalled & step_contacted & upright

    grav_x = asset.data.projected_gravity_b[:, 0]
    target_gx = _math.sin(_math.radians(pitch_target_deg))
    pitch_up = torch.exp(-torch.square(grav_x - target_gx) / (pitch_std * pitch_std))
    return gate.float() * pitch_up


def pitch_up_on_limb_contact(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    pitch_target_deg: float = -45.0,
    pitch_std: float = 0.70,
    force_threshold: float = 5.0,
    upright_gravity_z: float = -0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """PENALISE failing to pitch the nose up while a limb is against a step.

    Companion to :func:`pitch_up_when_stalled_at_step`, keyed to a DIFFERENT
    event: that term watches the front FEET (``front_limb_touch`` =
    ``{FL,FR}_foot_collision``), i.e. a jammed foot. This one watches the front
    HIPS (``{FL,FR}_hip_collision``) -- the body itself being too low relative to
    the step, for which pitch, not foot lift, is the corrective.

    Keyed to the HIPS rather than the thighs because the hip is geometrically the
    first thing to strike a tall riser. Forward extent from the base body at
    nominal stance:
        hip 0.2785 | foot 0.2056 | calf3 0.1941 | calf2 0.1836 | thigh2 0.1823
    The hip protrudes 7.3 cm beyond the foot and a vertical face meets it first
    at every riser height >= 0.35 m (foot leads below 0.10, calf between 0.10 and
    0.25, thigh only in a narrow band near 0.30). Measured at a 0.429 m riser:
    the hip fires on 2.45% of steps, 97.2% of them STALLS (vs 80.8% for the thigh
    and 6.5% for the front-foot trigger), and 2.38 of those 2.45 points are
    invisible to BOTH the thigh and shank sensors. 46% of front-thigh events have
    NO front-foot contact at all, so the foot-keyed term never sees them -- and
    the policy pitches the WRONG WAY into them (measured pitch at front-thigh
    contact +5.0 deg p50 / +27.5 deg p90, i.e. nose-DOWN, driving the body
    further into the riser).

    REWARD form: returns the Gaussian itself, so a POSITIVE weight pays for
    pitching toward the target. Bounded in [0, 1], 1 at target. The sign does not
    affect the pitch shaping -- ``-|w|(1-G)`` and ``+|w|G`` differ by a CONSTANT
    inside the gate, so ``dG/dpitch`` is identical; the constant only decides
    whether being in contact is net-costly (avoid the contact, and possibly the
    step) or net-neutral (tolerate it, and be paid for the recovery).

    The MAGNITUDE window is narrow and bounded on both sides:
      * LOWER, 0.636 -- rearing to -45 deg is itself penalised by
        ``flat_orientation`` (w -1.0, terrain-relative): -0.017 at the measured
        +7.4 deg to -0.500 at -45 deg, i.e. +0.483 to overcome against a gain of
        |w| * dG = |w| * 0.760. Below 0.636 the rear-up is net-NEGATIVE and the
        term cannot drive it at all.
      * UPPER, 0.75 -- holding the pose costs ``undesired_thigh_contact`` (-0.25
        per contacting body) plus ``flat_orientation`` (-0.50 at -45), so at or
        above 0.75 deliberate thigh contact becomes profitable to FARM.
    0.70 sits inside [0.636, 0.75]; +0.3 is BELOW the lower bound and inert.

    ``pitch_target_deg`` is PROVISIONAL: -30 matches the foot-keyed term, -60 is
    roughly the steepest rear-up the ``upright_gravity_z`` gate still admits, -45
    is the midpoint and wants a sweep to settle.

    ``pitch_std`` = 0.70 MAXIMISES THE MINIMUM GRADIENT over the correction
    required. The policy sits at +7.4 deg (nose-DOWN) when the gate fires, an
    error of 0.836 in ``sin(pitch)`` units against the -45 deg target. Over
    e in [0.15, 0.836]:
        std   miss@now  |grad|@now  min|grad|
        0.50    0.939      0.409      0.409
        0.70    0.760      0.820      0.585   <- max
        1.00    0.503      0.831      0.293
    The naive s = e*sqrt(2) = 1.18, which puts the gradient PEAK at today's
    error, is worse: the gradient then FADES as the robot improves, weakest
    exactly where the correction must finish. Widening costs some absolute
    pressure (penalty at the current pitch 0.939 -> 0.760, -19%); weight -1.21
    would restore it.
    """
    import math as _math

    from mjlab.sensor import ContactSensor

    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    f = contact.data.force
    assert f is not None
    touching = (torch.norm(f, dim=-1) > force_threshold).any(dim=-1)

    cmd = env.command_manager.get_command(command_name)
    moving = torch.norm(cmd[:, :2], dim=1) > command_threshold
    # Upright gate: past ~60 deg of tilt the robot is falling, not climbing,
    # and demanding more nose-up would fight the recovery.
    upright = asset.data.projected_gravity_b[:, 2] < upright_gravity_z
    gate = touching & moving & upright

    grav_x = asset.data.projected_gravity_b[:, 0]
    target_gx = _math.sin(_math.radians(pitch_target_deg))
    aligned = torch.exp(
        -torch.square(grav_x - target_gx) / (pitch_std * pitch_std)
    )
    return gate.float() * aligned


class feet_nominal_position:
    """Reward feet held near their NOMINAL stance position in the base frame.

    The nominal is not a hand-typed table: it is read once, on the first call, by
    running forward kinematics on the entity's own ``init_state`` keyframe (the
    same default pose the action offsets are relative to) and expressing each
    site in the ROOT-BODY frame, so it tracks any ``INIT_STATE`` change
    automatically.

    Measured in the BASE frame, so the term is invariant to position and heading,
    and on a slope it asks for the stance the base is tilted into rather than a
    world-horizontal one. Default is the horizontal (xy) components only: the
    vertical offset is ride height, which ``foot_clearance`` and the base-height
    terms already price. Set ``use_z=True`` to pin the full 3-D offset.

    An exp kernel on the per-foot distance, averaged over feet, so the term is
    BOUNDED in [0, 1] and is meant to run at a POSITIVE weight. A ``deadband``
    zeroes the distance inside a radius, so ordinary stepping and the lateral
    excursions a turn needs cost nothing and only a persistently splayed or
    tucked stance is priced. With ``deadband=0`` the term charges every swing
    phase and competes directly with locomotion -- keep the deadband at or above
    the stride the gait actually needs.

    Args:
      asset_cfg: must carry ``site_names`` for the foot/axle sites.
      std: exp kernel width [m] on the post-deadband distance.
      deadband: distance inside which a foot scores exactly 1.0 [m].
      use_z: measure the full 3-D offset instead of xy only.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        self._nominal_b: torch.Tensor | None = None

    def _resolve_nominal(
        self, env: ManagerBasedRlEnv, asset: Entity, site_ids: list[int]
    ) -> torch.Tensor:
        """Site offsets at the default joint pose, in the root frame.

        Runs FK on the SIM's own host-side ``mj_model`` rather than recompiling
        the entity spec: once the entity is attached to the scene,
        ``spec.compile()`` raises and ``spec.copy()`` is not a safe way out.
        Working off the live model also guarantees the nominal is the pose the
        running sim actually uses.

        The scratch ``MjData`` is thrown away, so this never touches sim state.
        The root free joint is placed at the origin with identity orientation,
        which makes the world frame the root frame and drops the rotation.
        """
        import mujoco
        import numpy as np

        model = env.sim.mj_model
        data = mujoco.MjData(model)
        idx = asset.indexing

        qpos = np.array(model.qpos0)
        free_adr = idx.free_joint_q_adr.detach().cpu().numpy()
        if free_adr.size:
            qpos[free_adr] = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        joint_adr = idx.joint_q_adr.detach().cpu().numpy()
        default = asset.data.default_joint_pos[0].detach().cpu().numpy()
        assert joint_adr.shape[0] == default.shape[0], (
            f"{joint_adr.shape[0]} joint qpos addresses vs {default.shape[0]} "
            "default joint positions"
        )
        qpos[joint_adr] = default

        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)

        # ``site_ids`` are ENTITY-LOCAL (resolved against ``asset.site_names``);
        # map them through the entity's indexing to global model ids.
        global_sites = idx.site_ids.detach().cpu().numpy()
        root_pos = np.array(data.xpos[idx.root_body_id])
        offsets = np.stack(
            [np.array(data.site_xpos[global_sites[sid]]) - root_pos for sid in site_ids]
        )
        return torch.tensor(
            offsets, dtype=torch.float32, device=asset.data.site_pos_w.device
        )

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
        std: float = 0.10,
        deadband: float = 0.05,
        use_z: bool = False,
    ) -> torch.Tensor:
        from mjlab.utils.lab_api.math import quat_apply_inverse

        asset: Entity = env.scene[asset_cfg.name]
        site_ids = asset_cfg.site_ids
        assert isinstance(site_ids, list) and site_ids, (
            "feet_nominal_position needs explicit site_names on asset_cfg"
        )

        if self._nominal_b is None:
            self._nominal_b = self._resolve_nominal(env, asset, list(site_ids))

        # [B, N, 3] site offsets from the base, rotated into the base frame.
        rel_w = asset.data.site_pos_w[:, site_ids] - asset.data.root_link_pos_w[
            :, None, :
        ]
        quat = asset.data.root_link_quat_w[:, None, :].expand(-1, len(site_ids), 4)
        rel_b = quat_apply_inverse(quat.reshape(-1, 4), rel_w.reshape(-1, 3)).view_as(
            rel_w
        )

        err = rel_b - self._nominal_b[None]
        if not use_z:
            err = err[..., :2]
        dist = (torch.norm(err, dim=-1) - deadband).clamp(min=0.0)
        return torch.exp(-torch.square(dist) / (std * std)).mean(dim=1)


class feet_distance_from_hips:
    """Penalize feet that are too far horizontally from hip default positions."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        self._asset_name = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG).name

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> torch.Tensor:
        asset: Entity = env.scene[asset_cfg.name]
        # Use joint positions to approximate — penalize calf joints far from default
        # (proxy for feet being far from nominal stance).
        calf_pos = asset.data.joint_pos
        default_pos = asset.data.default_joint_pos
        deviation = torch.abs(calf_pos - default_pos)
        return torch.sum(deviation, dim=1)


# --------------------------------------------------------------------------- #
# Action-term-scoped rate penalties (dhav1w)                                   #
# --------------------------------------------------------------------------- #
def _action_term_cols(
    env: ManagerBasedRlEnv,
    term_names: tuple[str, ...],
    local_index: int | None = None,
) -> list[int]:
    """Column indices of ``term_names`` inside the flat action vector.

    The ActionManager concatenates term slices in registration order; offsets are
    rebuilt here from ``active_terms`` / ``action_term_dim`` (cheap: a few ints)
    so the mapping can never drift from the manager's own routing.

    ``local_index``, if given, selects a SINGLE column within each named term
    (``offset + local_index``) instead of the term's whole range -- for scoping a
    penalty to one joint inside a multi-joint action term, e.g. the thigh column
    of a hip/thigh/calf ``Pos_{leg}`` term is local index 1, per the
    ``actuator_names=(hip, thigh, calf)`` order. Still derived from the manager's
    own offsets, so it cannot drift out of sync with a reordering the way a
    hardcoded flat index (e.g. ``[1, 5, 9, 13]``) could.
    """
    am = env.action_manager
    offsets: dict[str, tuple[int, int]] = {}
    idx = 0
    for name, dim in zip(am.active_terms, am.action_term_dim):
        offsets[name] = (idx, idx + dim)
        idx += dim
    cols: list[int] = []
    for name in term_names:
        assert name in offsets, f"unknown action term {name!r}; have {list(offsets)}"
        start, end = offsets[name]
        if local_index is None:
            cols.extend(range(start, end))
        else:
            assert 0 <= local_index < end - start, (
                f"local_index {local_index} out of range for term {name!r} "
                f"(dim {end - start})"
            )
            cols.append(start + local_index)
    return cols


def action_rate_l2_term(
    env: ManagerBasedRlEnv,
    action_term_names: tuple[str, ...] | list[str],
    max_delta: float | None = None,
) -> torch.Tensor:
    """``sum((a_t − a_{t−1})²)`` over the named action terms only.

    Lets the wheel-velocity slice carry a much lighter rate penalty than the
    leg-position slice (arXiv:2506.05516 §4.2: a leg-weight rate penalty spanning
    the wheels fights wheel-velocity tracking, while a fully unconstrained wheel
    slice lets the action std run away).

    ``max_delta`` clamps the per-action delta before squaring, bounding the term
    at ``len(cols) * max_delta^2``. Same shape and rationale as
    :func:`go2_parity_rewards.action_rate_l2`'s clamp.
    """
    am = env.action_manager
    cols = _action_term_cols(env, tuple(action_term_names))
    diff = am.action[:, cols] - am.prev_action[:, cols]
    if max_delta is not None:
        diff = torch.clamp(diff, -max_delta, max_delta)
    return torch.sum(torch.square(diff), dim=1)


def smoothness_term(
    env: ManagerBasedRlEnv,
    action_term_names: tuple[str, ...] | list[str],
    max_delta: float | None = None,
    local_index: int | None = None,
) -> torch.Tensor:
    """``sum((a_t − 2a_{t−1} + a_{t−2})²)`` over the named action terms only.

    ``max_delta`` clamps the per-action jerk before squaring (bounding the term
    at ``len(cols) * max_delta^2``); see :func:`action_rate_l2_term`.

    ``local_index`` scopes this to ONE column inside each named term (see
    :func:`_action_term_cols`) — e.g. ``action_term_names=POS_ACTION_TERMS,
    local_index=1`` is jerk on just the four thigh joints, not the full
    hip/thigh/calf slice each ``Pos_{leg}`` term carries. Jerk (not rate) is
    the right instrument for JITTER specifically: a steady ramp has constant
    ``a_t − a_{t−1}`` but zero second difference, while back-and-forth
    buzzing has near-zero mean rate and large jerk.
    """
    am = env.action_manager
    cols = _action_term_cols(env, tuple(action_term_names), local_index=local_index)
    jerk = am.action[:, cols] - 2.0 * am.prev_action[:, cols] + am.prev_prev_action[:, cols]
    if max_delta is not None:
        jerk = torch.clamp(jerk, -max_delta, max_delta)
    return torch.sum(torch.square(jerk), dim=1)


def action_saturation_l2_term(
    env: ManagerBasedRlEnv,
    action_term_names: tuple[str, ...] | list[str],
    threshold: float,
    max_excess: float | None = None,
) -> torch.Tensor:
    """``sum(max(0, |a| - threshold)^2)`` over the named action terms.

    A DEADZONE penalty on action MAGNITUDE, not on its differences: zero value
    and zero gradient inside ``|a| <= threshold``, quadratic outside.

    The wheel action terms are ``scale 5.0`` into a
    ``(-DHAV1W_WHEEL_VEL_LIMIT, +DHAV1W_WHEEL_VEL_LIMIT)`` velocity-target clip,
    so once ``|a| > VEL_LIMIT/scale`` NOTHING downstream -- physics, obs, or any
    reward reading the robot -- can distinguish ``a=13`` from ``a=84``. Every such
    term's gradient is identically zero out there while ``entropy_coef`` keeps
    paying to grow the action std, which is what let wheel std run 1.18 -> 84.

    ``action_rate_l2_term`` / ``smoothness_term`` DO see past the clip (they read
    the raw action) and, since ``E[(a_t - a_{t-1})^2] = (dmu)^2 + 2 s^2``, they
    are the instrument that opposes the STD. What they cannot see is a mean parked
    at a large constant: a wheel action pinned at 90 has delta 0 and jerk 0 while
    sitting 7.5x past the point where the command stops meaning anything. This
    term reads the LEVEL, not the change; the two are complements, use both.

    ``threshold`` should be the saturation point of the action's own pipeline
    (``VEL_LIMIT / scale``), NOT a tuning knob: below it the term must be exactly
    inert so it never taxes a legitimate full-speed command.

    ``max_excess`` clamps the excess before squaring, bounding the term at
    ``len(cols) * max_excess^2``. Required, not optional in practice: the raw
    action is bounded only by ``clip_actions`` (100), so an unclamped excess would
    square to ~7.7e3 per wheel -- exactly the unbounded-quadratic shape that took
    ``Loss/value`` to 388.
    """
    am = env.action_manager
    cols = _action_term_cols(env, tuple(action_term_names))
    excess = (am.action[:, cols].abs() - threshold).clamp(min=0.0)
    if max_excess is not None:
        excess = excess.clamp(max=max_excess)
    return torch.sum(torch.square(excess), dim=1)


def joint_pos_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
    riser_relax: float = 0.0,
    speed_relax: float = 0.0,
    speed_v0: float = 3.2,
    speed_v1: float = 4.2,
) -> torch.Tensor:
    """L2 leg-pose deviation that scales differently while running vs standing.

    ``riser_relax``: scaled by ``1 - riser_relax`` while a riser is flagged (a
    raised knee is the point of stepping). ``speed_relax``: scaled by
    ``1 - speed_relax * speed_gate(speed_v0, speed_v1)`` (a stride is the point
    of running).

    Moving (cmd or body vel above threshold) pays ``||q − q_default||``; standing
    pays ``stand_still_scale ×`` that, so idle poses get an extra pull-back to
    default. Scaled by uprightness (``clamp(−g_z, 0, 0.7)/0.7``) so a fallen
    robot isn't pose-penalized.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    running_reward = torch.linalg.norm(
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids],
        dim=1,
    )
    reward = torch.where(
        torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold),
        running_reward,
        stand_still_scale * running_reward,
    )
    reward *= torch.clamp(-asset.data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    if riser_relax > 0.0:
        reward = torch.where(riser_any(env), reward * (1.0 - riser_relax), reward)
    if speed_relax > 0.0:
        reward = reward * (1.0 - speed_relax * speed_gate(env, command_name, speed_v0, speed_v1))
    return reward


# --------------------------------------------------------------------------- #
# Wheel-contact maintenance (dhav1w anti-churn / anti-three-wheeling)          #
# --------------------------------------------------------------------------- #
def wheel_air_dwell(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    grace: float = 0.01,
    ramp: float = 0.04,
    command_name: str | None = None,
    relax_max: float = 0.0,
    vy_ref: float = 0.7,
    wz_ref: float = 2.0,
    stall_relax: float = 0.0,
    stall_velocity_threshold: float = 0.10,
    command_threshold: float = 0.1,
    stall_relax_hold: float = 0.0,
    riser_relax: float = 0.0,
    riser_ramp: float = 0.30,
    speed_relax: float = 0.0,
    speed_v0: float = 3.2,
    speed_v1: float = 4.2,
) -> torch.Tensor:
    """Bounded per-wheel airborne-dwell penalty (mean over wheels, 0..1).

    ``speed_relax`` (needs ``command_name``): scaled by
    ``1 - speed_relax * speed_gate(speed_v0, speed_v1)``; running past the
    wheels' rolling limit needs flight phases.

    ``riser_relax``: while any wheel is flagged against a riser
    (:func:`riser_state`), the ramp becomes ``riser_ramp`` (a swing that long
    is still free) and the result is scaled by ``1 - riser_relax``. The
    default 0.0 keeps the term unchanged.

    ``clamp((current_air_time − grace)/ramp, 0, 1)`` per wheel: zero during a
    short grace window, saturating at 1 once the wheel has been airborne for
    ``grace + ramp`` seconds. Catches both a wheel held 1 mm off the ground and
    one lifted permanently. Deliberately never fully command-gated: four-wheel
    support is desired while standing and coasting too.

    With ``command_name`` set and ``relax_max > 0`` the penalty is attenuated by
    up to ``relax_max`` in proportion to the LATERAL/YAW command magnitude
    (``|vy|/vy_ref + |wz|/wz_ref``, clamped to 1) -- dynamic skid-steer
    maneuvers legitimately unload wheels. Forward speed does not relax it.

    ``stall_relax``: additional attenuation while STALLED -- command active but
    projected velocity along the commanded direction below
    ``stall_velocity_threshold``, the same gate as the stall-recovery reward
    pack, which REWARDS lifting wheels at a step face. Steady tripod DRIVING has
    healthy projected velocity and never enters the relaxed regime, so the
    anti-three-wheeling pressure is preserved.

    ``stall_relax_hold``: seconds the relaxation PERSISTS after the stall flag
    clears. The clearing motion itself -- lifting wheels while accelerating over
    the step -- has healthy projected velocity, so the instantaneous gate
    re-applied the FULL dwell penalty at precisely the moment of stepping over,
    surcharging the wanted behaviour relative to a free push-back-and-retry loop.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    assert air is not None
    dwell = torch.clamp((air - grace) / ramp, min=0.0, max=1.0).mean(dim=1)
    if riser_relax > 0.0:
        on = riser_any(env)
        slow = torch.clamp((air - grace) / riser_ramp, min=0.0, max=1.0).mean(dim=1)
        dwell = torch.where(on, slow * (1.0 - riser_relax), dwell)
    if command_name is not None and relax_max > 0.0:
        cmd = env.command_manager.get_command(command_name)
        agility = torch.clamp(
            cmd[:, 1].abs() / vy_ref + cmd[:, 2].abs() / wz_ref, max=1.0
        )
        dwell = dwell * (1.0 - relax_max * agility)
    if command_name is not None and stall_relax > 0.0:
        asset: Entity = env.scene["robot"]
        cmd = env.command_manager.get_command(command_name)
        cmd_xy = cmd[:, :2]
        cmd_norm = torch.norm(cmd_xy, dim=1)
        cmd_dir = cmd_xy / cmd_norm.clamp(min=1e-3).unsqueeze(1)
        projected = torch.sum(asset.data.root_link_lin_vel_b[:, :2] * cmd_dir, dim=1)
        stalled = (cmd_norm > command_threshold) & (
            projected < stall_velocity_threshold
        )
        if stall_relax_hold > 0.0:
            hold = getattr(env, "_xt_wheel_dwell_hold", None)
            if hold is None or hold.shape[0] != env.num_envs:
                hold = torch.zeros(env.num_envs, device=env.device)
            hold = torch.clamp(hold - env.step_dt, min=0.0)
            hold = torch.where(
                stalled, torch.full_like(hold, stall_relax_hold), hold
            )
            hold = torch.where(
                env.episode_length_buf <= 1, torch.zeros_like(hold), hold
            )
            env._xt_wheel_dwell_hold = hold
            stalled = stalled | (hold > 0.0)
        dwell = torch.where(stalled, dwell * (1.0 - stall_relax), dwell)
    if command_name is not None and speed_relax > 0.0:
        dwell = dwell * (1.0 - speed_relax * speed_gate(env, command_name, speed_v0, speed_v1))
    return dwell


def wheel_touchdown_rate(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str | None = None,
    lateral_relax_max: float = 0.0,
    vy_ref: float = 0.4,
    riser_relax: float = 0.0,
    speed_relax: float = 0.0,
    speed_v0: float = 3.2,
    speed_v1: float = 4.2,
) -> torch.Tensor:
    """Touchdown events per second, summed over wheels.

    ``riser_relax``: scaled by ``1 - riser_relax`` while a riser is flagged
    (stepping needs touchdowns). ``speed_relax`` (needs ``command_name``):
    scaled by ``1 - speed_relax * speed_gate(speed_v0, speed_v1)`` (so does
    running).

    The ``/step_dt`` makes the configured weight approximately a cost per
    touchdown event (the reward manager multiplies by ``step_dt``). Pairs
    with :func:`wheel_air_dwell`: the dwell term alone can be gamed by rapid
    micro-hops that keep ``current_air_time`` under the grace window; pricing
    each contact cycle closes that loophole.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    rate = sensor.compute_first_contact(env.step_dt).float().sum(dim=1) / env.step_dt
    if command_name is not None and lateral_relax_max > 0.0:
        # Sidestepping needs touchdowns (fixed-axis wheels cannot roll sideways).
        vy = env.command_manager.get_command(command_name)[:, 1].abs()
        rate = rate * (1.0 - lateral_relax_max * torch.clamp(vy / vy_ref, max=1.0))
    if riser_relax > 0.0:
        rate = torch.where(riser_any(env), rate * (1.0 - riser_relax), rate)
    if command_name is not None and speed_relax > 0.0:
        rate = rate * (1.0 - speed_relax * speed_gate(env, command_name, speed_v0, speed_v1))
    return rate


def _wheel_contact_force_mag(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Per-wheel net contact-force magnitude ``|F_i|`` [B, N], current step.

    The sensor is built ``reduce="netforce"``/``num_slots=1`` against the
    terrain body, so each slot is ONE wheel's net force against the ground and
    a wheel out of contact reads exactly 0.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    force = sensor.data.force  # [B, N, 3] world, current step
    assert force is not None
    return torch.norm(force, dim=-1)  # [B, N]


def ground_reaction_force_when_moving(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    reference_force: float = 0.0,
    max_excess: float | None = None,
) -> torch.Tensor:
    """``moving * sum(max(0, |F_i| - reference_force)^2)`` -- price OVERLOAD, not load.

    EXCESS, not level. The four wheels must together carry ``mg``, and for a fixed
    total the sum of raw ``|F_i|^2`` is already minimised by even four-wheel
    contact, so that form evaluated to a near-constant ``(mg)^2/4`` -- measured
    ~-0.28/step unloaded and ~-0.62/step at the +10 kg payload ceiling, against
    ``base_height``'s -0.025 mean. That is a survival tax on being supported at
    all, worst for exactly the heavy-payload envs the term was added to help, and
    its only real gradient was "unload the wheels".

    Subtracting a per-wheel ``reference_force`` makes ordinary supported rolling
    score exactly 0, so only genuine overload registers: sustained hard loading
    after a touchdown, a wheel wedged against a riser face, or a wheel pressed
    hard under a heavier payload while climbing. That makes this a companion to
    :func:`go2_parity_rewards.soft_landing` (the touchdown SPIKE) rather than a
    tax on the stance phase between touchdowns.

    Gated to ``||cmd|| > command_threshold`` -- the same MOVING envelope
    ``soft_landing`` uses. Mutually exclusive with
    :func:`ground_reaction_force_when_stalled` by construction (the gates are
    exact negations of each other on the same ``cmd_norm``), so the two together
    price every step exactly once.

    ``reference_force`` should be the per-wheel STATIC share at the payload
    CEILING, not at the nominal mass, so no env pays merely for standing up; a
    lighter env then gets extra headroom before the term bites, which is the
    conservative direction. FLAGGED, not fixed: the payload-invariant form would
    derive it per env from that env's randomized total mass.

    ``max_excess`` clamps the excess before squaring (wired through
    ``_clamp_unbounded_penalties``, not the term's own params).
    """
    force_mag = _wheel_contact_force_mag(env, sensor_name)
    excess = (force_mag - reference_force).clamp(min=0.0)
    if max_excess is not None:
        excess = excess.clamp(max=max_excess)
    penalty = torch.sum(torch.square(excess), dim=1)
    command = env.command_manager.get_command(command_name)
    assert command is not None
    cmd_norm = torch.norm(command[:, :3], dim=1)
    return (cmd_norm > command_threshold).float() * penalty


def ground_reaction_force_when_stalled(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    max_deviation: float | None = None,
) -> torch.Tensor:
    """``no_command * sum((|F_i| - mean_j |F_j|)^2)`` -- price load IMBALANCE while parked.

    IMBALANCE, not level. A parked robot has no lever on its total ground
    reaction at all -- it cannot stand on the ground and not push on it -- so a
    ``sum(|F_i|^2)`` form had nothing the policy could act on while stalled and
    reduced to a constant offset making standing worth ~-0.28/step less.

    What a parked robot CAN change is how the load is DISTRIBUTED across the four
    wheels, by shifting its stance to re-centre itself under the load. That is
    also exactly what the payload band perturbs: a ``base_inertia`` override
    shifts the COM up to +-2.5 cm in x/y, which lands as uneven per-wheel static
    load. The deviation-from-mean form gives a live gradient on precisely that
    while being INVARIANT to payload mass (a perfectly balanced stance scores 0
    at any mass); the heavier-payload half is dropped deliberately because it was
    never actionable.

    Standing on three wheels is caught for free: the airborne wheel reads 0 and
    the mean pulls away from the three loaded ones, so every wheel deviates.

    Mutually exclusive with :func:`ground_reaction_force_when_moving` by
    construction -- see its docstring.

    ``max_deviation`` clamps ``||F_i| - mean|`` before squaring; wired through
    ``_clamp_unbounded_penalties`` for the same reason as ``max_excess``.
    """
    force_mag = _wheel_contact_force_mag(env, sensor_name)
    deviation = (force_mag - force_mag.mean(dim=1, keepdim=True)).abs()
    if max_deviation is not None:
        deviation = deviation.clamp(max=max_deviation)
    penalty = torch.sum(torch.square(deviation), dim=1)
    command = env.command_manager.get_command(command_name)
    assert command is not None
    cmd_norm = torch.norm(command[:, :3], dim=1)
    return (cmd_norm < command_threshold).float() * penalty


def foot_trapped_under_step(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    projected_velocity_frac: float = 0.5,
    projected_velocity_min: float = 0.10,
    projected_velocity_max: float = 0.50,
    min_upward_force: float = 1.0,
    max_extract_rate: float = 0.5,
) -> torch.Tensor:
    """Reward extracting a foot that is TRAPPED UNDER a step (ascent).

    Detection uses the contact UNILATERALITY condition. A foot in normal stance
    can only be pushed UP by the ground, so in this sensor's convention (force
    the ROBOT exerts on the terrain) a supporting foot always reports
    ``f_z < 0``. A **positive** ``f_z`` means the foot is pushing UP against
    something ABOVE it -- physically only possible when it is hooked under an
    overhang: the nose of the tread above while climbing, or inside the gap of an
    open stair. Nothing in normal locomotion produces it.

    Measured over 400 k foot-samples: the violation fires on 0.000% of loaded
    feet on flat, on slopes and on every DESCENDING stair family, and on 2.6-2.8%
    of stalled feet on the two ASCENDING families. Zero false positives across
    114 k flat samples at 2.5 m/s. High precision, low recall: a reliable
    TRIGGER, not a primary anti-jam signal.

    ``sensor_name`` MUST be a per-contact sensor (``reduce="none"``,
    ``global_frame=True``, ``num_slots >= 2``, with ``normal``/``tangent`` in
    ``fields``). The netforce reduction sums all contacts on a foot, so a foot
    that is simultaneously supporting (large -z) and hooked (small +z) reports a
    net that stays negative and the trap is masked -- per-contact resolution
    roughly doubles detection (0.080% -> 0.184% of loaded feet).

    Payout is the foot site's upward velocity relative to the base (the same
    extraction measure :func:`go2_parity_rewards.lift_limb_on_face_contact`
    uses), gated on the robot also being stalled, so it pays only for actually
    freeing the foot.
    """
    from xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards import stall_gate

    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    f = contact.data.force
    assert f is not None
    # [B, n_feet*n_slots, 3] -> [B, n_feet, n_slots, 3]
    n_feet = len(asset_cfg.site_ids)
    fr = f.view(f.shape[0], n_feet, -1, 3)
    mags = torch.norm(fr, dim=-1)
    # a real contact pushing UP on the foot = trapped under something
    trapped = ((mags > min_upward_force) & (fr[..., 2] > min_upward_force)).any(dim=-1)

    site_vel_z = (
        asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 2]
        - asset.data.root_link_lin_vel_w[:, 2:3]
    )
    extract = torch.clamp(site_vel_z, min=0.0, max=max_extract_rate)
    stalled = stall_gate(
        env, asset, command_name, command_threshold, projected_velocity_min,
        projected_velocity_frac, projected_velocity_min, projected_velocity_max,
    ).unsqueeze(1)
    return torch.sum((trapped & stalled).float() * extract, dim=1)


def stance_contact_when_still(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.05,
    grace: float = 0.15,
    ramp: float = 0.15,
) -> torch.Tensor:
    """Penalize feet held off the ground while the robot is told to STAND.

    Mean over feet of ``clamp((air_time - grace)/ramp, 0, 1)``, gated to commands
    below ``command_threshold`` (full 3-D twist norm, so a yaw-only command still
    counts as "moving" and turning in place is never taxed).

    THE COMMAND GATE IS LOAD-BEARING. An ungated wheel-style dwell penalty is
    correct for a WHEELED robot -- wheels should stay down even while driving --
    but wrong for a LEGGED one, which must lift feet to move at all. Measured:
    with grace 0.01 / ramp 0.04 it scored 0.351 while WALKING against 0.252 for
    the standing tripod it was meant to fix, i.e. it charged normal locomotion
    MORE than the pathology (34.5% of foot-samples on a healthy stair climber
    exceeded the full-penalty threshold), and a stair run started with it
    collapsed to mean episode length 33/1500 with 109 base-contact terminations.

    The pathology it targets is specifically a ZERO-COMMAND one: a trained policy
    stood on three legs 99.9% of the time at rest (one rear foot at 0.1% contact
    duty) because nothing in the reward set required ground contact and unloading
    a leg REDUCES joint_torques / mechanical_power / torque_reserve. Gating to
    near-zero commands prices exactly that, and is inert during locomotion.

    ``grace``/``ramp`` are far longer than the wheeled term's (0.15 s vs 0.01 s):
    a standing robot may still make brief postural adjustments.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    assert air is not None
    lifted = torch.clamp((air - grace) / ramp, min=0.0, max=1.0).mean(dim=1)
    cmd = env.command_manager.get_command(command_name)
    still = (torch.norm(cmd[:, :3], dim=1) < command_threshold).float()
    return still * lifted


def track_lin_vel_axis_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    axis: int,
    k: float = 0.4,
    k_cross: float = 0.11,
    std_base: float = 0.09,
    std_max: float = 1.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """PER-AXIS linear velocity tracking (axis 0 = x, 1 = y).

    Replaces the combined 2-D kernel ``exp(-||cmd_xy - v_xy||^2/s^2)``, which
    scores only the error MAGNITUDE and therefore cannot express "hold y at zero
    while chasing x". Two measured defects of the combined form:

    * **Error masking.** ``dR/de_y ~ R``, so sensitivity to lateral error
      collapses along with the reward. A 0.3 m/s drift costs 0.302 when x is
      perfect but only 0.023 when x is off by 0.8 -- 13x cheaper exactly when the
      robot is struggling and most likely to drift. Per-axis terms charge the
      same 0.151 regardless.
    * **Wide sigma on a pure-forward command.** With a per-command std the
      combined kernel takes sigma from ``||cmd_xy||``, so cmd=(1.2, 0) gives
      sigma=0.81 and 0.5 m/s of sideways drift still scores 0.68. Here sigma_y
      derives from ``|cmd_y|`` instead.

    ``std = k*|cmd_axis| + k_cross*|cmd_other| + std_base`` -- the cross term is
    the point. Legged gait produces real body sway that grows with speed
    (measured ``p90(|v_y|) = 0.053*cmd_x + 0.043``); requiring that p90 to still
    score >= 0.8 gives ``std >= 2.12*p90``, i.e. exactly
    ``0.11*|cmd_other| + 0.09``. A FIXED floor cannot do this -- 0.09 would punish
    normal walking sway, while a floor wide enough for 2 m/s walking (0.31) would
    let a standing robot drift freely. With the cross term the healthy p90 scores
    ~0.79 at every speed while a genuine 0.5 m/s drift at cmd 1.0 scores 0.002.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    c_on = cmd[:, axis].abs()
    c_off = cmd[:, 1 - axis].abs()
    v = asset.data.root_link_lin_vel_b[:, axis]
    std = torch.clamp(k * c_on + k_cross * c_off + std_base, max=std_max)
    return torch.exp(-torch.square(cmd[:, axis] - v) / (std * std))


def track_avg_lin_vel_axis_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    axis: int,
    k: float = 0.4,
    k_cross: float = 0.11,
    std_base: float = 0.09,
    std_max: float = 1.5,
    window_s: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-axis variant of the 1 s-EMA averaged tracking term.

    Splitting this alongside the instantaneous term matters: leaving the
    averaged reward combined would re-introduce the same error masking on the
    averaged signal. Shares the EMA state with the other avg terms.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    v = asset.data.root_link_lin_vel_b[:, :2]
    alpha = min(float(env.step_dt) / max(float(window_s), 1e-3), 1.0)
    ema = getattr(env, "_xt_avgvel_ema", None)
    prev_cmd = getattr(env, "_xt_avgvel_cmd", None)
    if ema is None or ema.shape != v.shape or prev_cmd is None:
        ema = v.clone()
    else:
        just_reset = env.episode_length_buf <= 1
        new_leg = torch.any(cmd != prev_cmd, dim=1) | just_reset
        ema = torch.where(new_leg.unsqueeze(1), v, (1.0 - alpha) * ema + alpha * v)
    env._xt_avgvel_ema = ema.detach()
    env._xt_avgvel_cmd = cmd.clone()
    c_on = cmd[:, axis].abs()
    c_off = cmd[:, 1 - axis].abs()
    std = torch.clamp(k * c_on + k_cross * c_off + std_base, max=std_max)
    return torch.exp(-torch.square(cmd[:, axis] - ema[:, axis]) / (std * std))


# --- Support-polygon stability ---------------------------------------------
# The rest of the set prices the SYMPTOMS of losing balance -- attitude error,
# base contact, wheel lift, per-wheel load imbalance -- but nothing prices the
# geometric condition that produces them: the ground-projected centre of mass
# leaving the convex hull of the ground contact points. Once it does, the net
# gravity moment about the hull edge is unrecoverable by any joint torque and the
# robot is already falling.
#
# The terms below give a live, signed gradient on that margin, evaluated at a
# LOOK-AHEAD point rather than at the current COM -- see
# :func:`support_polygon_margin` for the geometry and
# :func:`com_outside_support_polygon` for the look-ahead.

# Sentinel used in place of +/-inf for masked-out candidates, so that an env with
# no usable geometry yields a large FINITE margin instead of an inf that turns
# into nan the moment a caller multiplies it by a zero gate.
_SUPPORT_BIG = 1.0e6


def support_polygon_margin(
    points_xy: torch.Tensor,
    active: torch.Tensor,
    query_xy: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Signed distance from ``query_xy`` to the convex hull of the active points.

    Returns ``[B]``: **positive** = the query lies OUTSIDE the hull by that many
    metres, **negative** = it lies inside with that much clearance to the nearest
    hull edge, ``0`` = exactly on the boundary. EXACT, to float precision.

    NO CONVEX HULL IS BUILT, and none needs to be: an ordered hull would require
    a sort whose ORDER depends on which wheels happen to be in contact, i.e.
    data-dependent control flow on GPU, for a 4-point polygon. Instead both
    branches are taken over ALL index pairs and selected at the end, which is
    branch-free and batches over envs.

    * **Sign and inside clearance.** For each ordered pair ``(i, j)`` of active
      points, the directed line ``i -> j`` with right-normal ``n`` is a SUPPORTING
      line of the hull exactly when ``n.(p_k - p_i) <= 0`` for every active ``k``
      (the gift-wrapping condition), and then ``n`` is an outward normal. The
      signed distance to that supporting half-plane is ``s = n.(q - p_i)``, and
      ``max s`` over supporting pairs is the exact signed distance whenever it is
      ``<= 0`` -- for an interior point of a convex polygon the nearest boundary
      point is the perpendicular foot on some edge line.

    * **Outside distance.** Once ``max s > 0`` the half-plane maximum only bounds
      the distance from below (a query past a CORNER is nearer the vertex than
      either adjacent edge line). There the exact answer is ``min`` of the
      point-to-SEGMENT distance over all index pairs, including ``i == j``. Every
      hull edge is one of those pairs, and every other pair is a chord lying
      INSIDE the hull that can only score further away, so the min over all pairs
      equals the min over hull edges exactly.

    It degrades correctly as contacts drop out, with no special case in the code:
    two active points give the true point-to-segment distance, one gives the
    point-to-point distance. Both are physically right -- a robot on two wheels is
    stable only if the COM projects onto the line between them.

    Everything is recentred on ``query_xy`` before the geometry, which matters in
    float32: contact points arrive in WORLD coordinates that can be tens of
    metres from the origin, where these differences would otherwise lose most of
    their significant digits.

    Args:
      points_xy: ``[B, N, 2]`` candidate contact points, ground plane.
      active: ``[B, N]`` bool, which points are actually load-bearing.
      query_xy: ``[B, 2]`` the point to test.
      eps: degeneracy floor [m] -- edges shorter than this are skipped, and the
        supporting-line test admits points up to this far on the wrong side.

    With NO active points there is no geometry at all and the return is the
    ``_SUPPORT_BIG`` sentinel; callers are expected to gate that case off.
    """
    p = points_xy - query_xy.unsqueeze(1)  # [B, N, 2], query at the origin
    pair_ok = active.unsqueeze(2) & active.unsqueeze(1)  # [B, N, N]

    p_i = p.unsqueeze(2)  # [B, N, 1, 2]
    edge = p.unsqueeze(1) - p_i  # [B, N, N, 2]  p_j - p_i
    edge_len = torch.norm(edge, dim=-1)  # [B, N, N]

    # --- sign / inside clearance: supporting half-planes ---------------------
    normal = torch.stack([edge[..., 1], -edge[..., 0]], dim=-1) / edge_len.clamp(
        min=eps
    ).unsqueeze(-1)
    # side[b, i, j, k] = n_ij . (p_k - p_i)
    side = (normal.unsqueeze(3) * (p[:, None, None] - p_i.unsqueeze(3))).sum(dim=-1)
    supports = (side <= eps) | ~active[:, None, None, :]
    supporting = supports.all(dim=-1) & pair_ok & (edge_len > eps)  # [B, N, N]
    # q sits at the origin after recentring, so n.(q - p_i) = -n.p_i.
    signed = -(normal * p_i).sum(dim=-1)  # [B, N, N]
    signed = torch.where(supporting, signed, signed.new_full((), -_SUPPORT_BIG))
    inside_margin = signed.flatten(1).max(dim=1).values  # [B]

    # --- outside distance: nearest point on any pair segment -----------------
    length_sq = edge_len * edge_len
    t = (-(p_i * edge).sum(dim=-1) / length_sq.clamp(min=eps * eps)).clamp(0.0, 1.0)
    t = torch.where(length_sq > eps * eps, t, torch.zeros_like(t))
    nearest = p_i + t.unsqueeze(-1) * edge  # [B, N, N, 2]
    pair_dist = torch.norm(nearest, dim=-1)  # [B, N, N]  (query is the origin)
    pair_dist = torch.where(pair_ok, pair_dist, pair_dist.new_full((), _SUPPORT_BIG))
    outside_dist = pair_dist.flatten(1).min(dim=1).values  # [B]

    is_inside = supporting.flatten(1).any(dim=1) & (inside_margin <= 0.0)
    return torch.where(is_inside, inside_margin, outside_dist)


def _whole_body_com_state(asset: Entity) -> tuple[torch.Tensor, torch.Tensor]:
    """``(com_pos_w [B, 3], com_lin_vel_w [B, 3])`` for the WHOLE robot.

    Not ``root_com_*``: those are the BASE LINK's inertial frame, which on a
    quadruped moves several centimetres from the true whole-body COM as the legs
    fold, and which by construction cannot see the leg configuration the policy
    is being asked to fix. Position comes from MuJoCo's ``subtree_com`` at the
    root body (the exact mass-weighted mean over the robot's subtree); velocity
    is the matching mass-weighted mean of the per-body COM velocities, i.e. total
    linear momentum over total mass.

    ``model.body_mass`` may or may not carry a leading world dimension depending
    on whether an event randomizes it, so both layouts are handled.
    """
    data = asset.data
    com_pos_w = data.data.subtree_com[:, data.indexing.root_body_id]  # [B, 3]

    body_mass = data.model.body_mass
    if body_mass.ndim == 1:
        mass = body_mass[data.indexing.body_ids].unsqueeze(0)  # [1, nb]
    else:
        mass = body_mass[:, data.indexing.body_ids]  # [B or 1, nb]
    mass = mass.unsqueeze(-1)  # [., nb, 1]
    body_vel = data.body_com_lin_vel_w  # [B, nb, 3]
    com_vel_w = (body_vel * mass).sum(dim=1) / mass.sum(dim=1).clamp(min=1e-6)
    return com_pos_w, com_vel_w


def com_outside_support_polygon(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    alpha: float = 0.10,
    contact_force_threshold: float = 1.0,
    safety_margin: float = 0.0,
    min_contacts: int = 3,
    max_distance: float | None = None,
) -> torch.Tensor:
    """Penalize the look-ahead COM leaving the support polygon.

    ``penalty = clamp(d(com_xy + alpha * v_com_xy, hull) + safety_margin, 0)^2``

    where ``hull`` is the convex hull of the ground-plane positions of the
    LOAD-BEARING contact sites and ``d`` is the signed distance of
    :func:`support_polygon_margin` (positive outside). Squared, so the term is
    ``C1`` at the boundary rather than kinked and a small excursion is cheap while
    a real tip-over is not; units are m^2.

    THE PROJECTION IS WORLD ``xy``, NOT TERRAIN-RELATIVE, and that is exact
    rather than an approximation that breaks on slopes: both the COM and the
    contact points are projected along GRAVITY, and the tipping moment about a
    hull edge is generated by gravity alone. The horizontal projection
    foreshortens correctly as the terrain tilts (an up-slope contact point
    projects closer to the COM), so a robot parked across a 45 deg tile reads a
    genuinely smaller margin. Sliding is NOT modelled -- that is a friction-cone
    question and a different term.

    CONTACT POINTS ARE THE AXLE SITES, not the true contact patches, which the
    ``netforce``-reduced sensor does not report. For a wheel rolling on a surface
    the patch sits directly below the axle, so the two agree exactly in this
    ground-plane projection; they diverge only when a wheel is loaded on its
    shoulder against a riser FACE, where the patch moves outward by up to the
    wheel radius and this term is therefore CONSERVATIVE (it under-reports the
    available support). ``asset_cfg.site_ids`` must be ordered to match the
    sensor's slots -- both are built from ``LEG_ORDER`` -- and the lengths are
    asserted equal.

    ALPHA IS A LOOK-AHEAD, NOT A CAPTURE POINT. The extrapolation
    ``com + alpha * v`` is the classical extrapolated-COM / capture-point form,
    whose physical constant is ``alpha = sqrt(h / g)`` -- 0.20 s at dhav1w's
    measured 0.379 m COM height (0.293 m above the axles at the default stance,
    plus the 0.086 m wheel radius). That value answers "can this robot come to a
    stop without moving a foot", the right question for a LEGGED robot mid-step
    and the wrong one for a WHEELED one: steady rolling has no tipping moment at
    all, yet at 2 m/s the physical alpha puts the extrapolated point 0.39 m ahead
    of the COM -- past the 0.2235 m front axle -- and would price ordinary fast
    driving as a fall. (The strictly correct wheeled criterion uses ACCELERATION,
    the ZMP ``com + (h/g) * a_com``, which is NOT what is implemented here.)

    What IS implemented is a predictive margin: where the COM will be in
    ``alpha`` seconds relative to the wheels it is standing on. Genuinely useful
    on stairs, where a wheel takes finite time to reposition, but it charges
    steady high-speed driving too, so ``alpha`` should be SMALL (default 0.10 s,
    half the physical value) and the weight set so the residual charge is a
    nudge. At 0.10 s the penalty stays exactly 0 up to 2.2 m/s of pure forward
    motion on a nominal four-wheel stance.

    Args:
      sensor_name: contact sensor whose slots are the candidate contacts.
      asset_cfg: must carry ``site_names`` for the per-contact sites, in sensor
        slot order.
      alpha: velocity look-ahead [s]. ``0`` reduces this to the static condition.
      contact_force_threshold: ``|F| > this`` counts as load-bearing [N].
      safety_margin: shrink the polygon inward by this before measuring [m], so
        the term bites before the true boundary. ``0`` prices only real exits.
      min_contacts: below this many load-bearing contacts the term returns 0.
        Default 3, the smallest count for which the hull is a 2-D REGION rather
        than a segment. Not a computational limit -- the margin degrades correctly
        at 1 and 2 contacts, see :func:`support_polygon_margin` -- but a
        deliberate one: a wheeled base crossing a 0.25 m riser passes through
        two-wheel states routinely, and there the segment distance is ~0.22 m (the
        COM is a half-wheelbase behind the front axle) on essentially every climb,
        so the term would saturate on normal stair behaviour instead of pricing
        tipping. Those transients are already priced by ``wheel_air_dwell`` and by
        base-contact termination. At 3 contacts the signal is the one worth
        having: a diagonal tripod puts the COM ON the long edge, margin ~0, so the
        term is silent until the robot moves TOWARD the lifted corner.
      max_distance: clamp the excess before squaring [m]; wired through
        ``_clamp_unbounded_penalties`` like every other term of this shape.
    """
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]

    force = sensor.data.force  # [B, N, 3]
    assert force is not None
    site_ids = asset_cfg.site_ids
    assert len(site_ids) == force.shape[1], (
        f"{sensor_name} has {force.shape[1]} slots but asset_cfg lists "
        f"{len(site_ids)} sites; the two must be in the same order"
    )
    active = torch.norm(force, dim=-1) > contact_force_threshold  # [B, N]

    points_xy = asset.data.site_pos_w[:, site_ids, :2]  # [B, N, 2]
    com_pos_w, com_vel_w = _whole_body_com_state(asset)
    query_xy = com_pos_w[:, :2] + alpha * com_vel_w[:, :2]

    margin = support_polygon_margin(points_xy, active, query_xy)
    excess = (margin + safety_margin).clamp(min=0.0)
    if max_distance is not None:
        excess = excess.clamp(max=max_distance)
    penalty = torch.square(excess)
    defined = active.sum(dim=1) >= min_contacts
    return torch.where(defined, penalty, torch.zeros_like(penalty))


def terminated_after_iters(
    env: ManagerBasedRlEnv,
    start_iter: int,
    steps_per_iter: int,
) -> torch.Tensor:
    """1.0 for envs that terminated this step, but only after ``start_iter``.

    Same signal as ``go2_parity_rewards.is_terminated`` (time-outs excluded --
    ``termination_manager.terminated`` already masks them), gated so the term is
    identically zero for the first ``start_iter`` PPO iterations: an early
    termination penalty teaches survival-by-standing-still before the tracking
    reward has anything to trade against it.

    ``common_step_counter`` counts env steps, not iterations, so
    ``steps_per_iter`` MUST equal the runner's / PPO cfg's ``num_steps_per_env``.
    If the two drift apart the gate simply opens at the wrong iteration -- it
    cannot silently no-op.

    Args:
      start_iter: first PPO iteration at which the term becomes active.
      steps_per_iter: runner ``num_steps_per_env``, used to convert the env-step
        counter into iterations.
    """
    it = int(env.common_step_counter) // int(steps_per_iter)
    if it < start_iter:
        return torch.zeros(env.num_envs, device=env.device)
    return env.termination_manager.terminated.float()


# --------------------------------------------------------------------------- #
# Speed stage: leg propulsion past the wheels' rolling limit                  #
# --------------------------------------------------------------------------- #
def speed_gate(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
) -> torch.Tensor:
    """``[B]`` in [0, 1]: 0 up to a commanded |vx| of ``v0``, 1 from ``v1`` on.

    Keyed on the COMMAND, not the body speed, so the policy can see the regime
    it is paid for. The wheels roll out at 40 rad/s x 0.086 m = 3.44 m/s and
    above 45 rad/s a grounded wheel is forced to brake (``dc_motor_clip``'s
    torque ceiling goes negative past the no-load speed), so from ~3.9 m/s the
    legs have to carry the robot: wheels held in stance, flight phases.
    """
    vx = env.command_manager.get_command(command_name)[:, 0].abs()
    return torch.clamp((vx - v0) / max(v1 - v0, 1e-6), min=0.0, max=1.0)


def track_yaw_at_speed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    max_lat_acc: float = 3.0,
    std: float = 0.3,
    v0: float = 3.0,
    v1: float = 4.0,
    min_yaw_cmd: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Turning at speed, toward a SAFE yaw rate: ``exp(-((wz - target) /
    std)^2)`` with ``target = sign(wz_cmd) min(|wz_cmd|, max_lat_acc / |vx|)``
    (``vx`` the body's forward speed), paid under :func:`speed_gate` and only
    while ``|wz_cmd| >= min_yaw_cmd``.

    A turn at speed ``v`` and rate ``wz`` needs a sideways acceleration
    ``v wz``. The full command range (1.1 rad/s at 5.5 m/s = 6 m/s^2) is past
    a static rollover bound of ``g x half-track / COM height`` (~4.3 m/s^2
    nominal, ~3.3 with a payload 14 cm higher), so this term pays the largest
    turn the robot can hold and no more; ``track_ang_vel_z`` still asks for the
    full command. Its exp kernel (std 0.4 |cmd|) pays ~0.05 at a 0.77 rad/s
    error, and the yaw barrier saturates at its cap, so neither moved
    model_35900 off 0.33 rad/s on a 1.1 rad/s command at 5.1 m/s
    (custom eval ``turn_at_speed``); this kernel keeps a gradient over that range."""
    asset: Entity = env.scene[asset_cfg.name]
    wz_cmd = env.command_manager.get_command(command_name)[:, 2]
    vx = asset.data.root_link_lin_vel_b[:, 0].abs().clamp_min(0.5)
    target = torch.sign(wz_cmd) * torch.minimum(wz_cmd.abs(), max_lat_acc / vx)
    e = asset.data.root_link_ang_vel_b[:, 2] - target
    pay = torch.exp(-torch.square(e / std)) * (wz_cmd.abs() >= min_yaw_cmd).float()
    return speed_gate(env, command_name, v0, v1) * pay


_SPEED_RELAXED_INNER: dict[str, object] = {}


def speed_relaxed(
    env: "ManagerBasedRlEnv",
    _inner: str,
    _cmd: str = "twist",
    _v0: float = 3.2,
    _v1: float = 4.2,
    _relax: float = 0.5,
    **inner_params,
) -> torch.Tensor:
    """``inner(env, **inner_params) * (1 - _relax * speed_gate)``.

    Wraps an existing reward term so it fades by ``_relax`` as the commanded
    speed crosses ``_v0 -> _v1`` (``_relax = 1`` switches it off at speed).
    ``_inner`` is the dotted ``module.function`` of the wrapped term; the
    remaining params are passed through untouched, so the config helper only
    has to swap ``func`` and prepend the underscore keys (SceneEntityCfg values
    stay at the top level, where the manager resolves them).
    """
    fn = _SPEED_RELAXED_INNER.get(_inner)
    if fn is None:
        mod, name = _inner.rsplit(".", 1)
        fn = getattr(importlib.import_module(mod), name)
        _SPEED_RELAXED_INNER[_inner] = fn
    return fn(env, **inner_params) * (1.0 - _relax * speed_gate(env, _cmd, _v0, _v1))


def speed_scaled(
    env: "ManagerBasedRlEnv",
    _inner: str,
    _cmd: str = "twist",
    _gain: float = 0.5,
    **inner_params,
) -> torch.Tensor:
    """``inner(env, **inner_params) * (1 + _gain * |cmd_x|)``.

    The opposite of :func:`speed_relaxed`: the term grows with the commanded
    forward speed. A constant heading error moves the robot sideways at
    ``v sin(err)``, so a fixed price on the error is a price per radian that
    gets cheaper per metre of drift the faster it runs. ``_inner`` and the
    pass-through params work as in :func:`speed_relaxed`."""
    fn = _SPEED_RELAXED_INNER.get(_inner)
    if fn is None:
        mod, name = _inner.rsplit(".", 1)
        fn = getattr(importlib.import_module(mod), name)
        _SPEED_RELAXED_INNER[_inner] = fn
    vx = env.command_manager.get_command(_cmd)[:, 0].abs()
    return fn(env, **inner_params) * (1.0 + float(_gain) * vx)


def bound_gait(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    std: float = 0.1,
    max_err: float = 0.2,
    overlap_tol: float = 0.05,
) -> torch.Tensor:
    """Clock-free bound guidance, paid in proportion to :func:`speed_gate`.

    ``sync``: the two wheels of a pair (FL-FR, RL-RR) share their air and
    contact times (the :func:`lateral_trot_sync` kernel on the other pairing;
    the mirror actor makes this the natural fast gait). ``overlap``: how long
    BOTH pairs have been on the ground together, ``min over the four contact
    times / overlap_tol`` clamped to 1. Rolling keeps all four down for seconds
    (overlap 1, reward 0); a bound has at most a short front/rear hand-over;
    flight (all four up) is free, since it is how the swing pair gets forward.
    Nothing here says how often to stride: tracking and the actuators decide.
    Wheel order in the contact sensor: FL, FR, RL, RR. In [0, 1].
    """
    contact: ContactSensor = env.scene[sensor_name]
    air = contact.data.current_air_time
    con = contact.data.current_contact_time
    assert air is not None and con is not None
    m2 = max_err ** 2

    def _sync(a, b):
        e = (torch.clip(torch.square(air[:, a] - air[:, b]), max=m2)
             + torch.clip(torch.square(con[:, a] - con[:, b]), max=m2))
        return torch.exp(-e / std)

    sync = _sync(0, 1) * _sync(2, 3)
    both_down = torch.minimum(torch.minimum(con[:, 0], con[:, 1]),
                              torch.minimum(con[:, 2], con[:, 3]))
    overlap = torch.clamp(both_down / overlap_tol, max=1.0)
    return speed_gate(env, command_name, v0, v1) * sync * (1.0 - overlap)


def wheel_overspeed(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    limit: float = 44.0,
) -> torch.Tensor:
    """``sum_wheels max(0, |omega_joint| - limit)`` [rad/s].

    Past the no-load speed (45 rad/s) the wheel motor can only brake, so a
    wheel spinning that fast against its calf is either being dragged along the
    ground above 3.8 m/s (braking the body) or spun up in the air for a rolling
    touchdown (which then brakes). Both are the opposite of holding the wheel in
    stance. Small weight: a nudge for credit assignment, the physics does the
    rest.
    """
    asset: Entity = env.scene[asset_cfg.name]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids].abs()
    return torch.clamp(w - limit, min=0.0).sum(dim=1)


def sprint_speed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    cmd_min: float = 3.5,
    v_floor: float = 3.0,
    v_ceiling: float = 6.0,
    cap_at_command: bool = False,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Forward speed above ``v_floor`` [m/s], clamped at ``v_ceiling``, on envs
    commanded at least ``cmd_min``: every 0.1 m/s past the rolling limit pays,
    whatever the tracking kernel thinks of the shortfall to a 6 m/s command.
    In [0, v_ceiling - v_floor].

    ``cap_at_command``: pay ``min(v, cmd_x)`` instead of ``v``, so speed beyond
    the command earns nothing. Without it the term pays overshoot: the sprint5
    run (model_8100) ran 4.3-4.8 m/s for every command from 3.5 to 5.0."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    v = asset.data.root_link_lin_vel_b[:, 0]
    if cap_at_command:
        v = torch.minimum(v, cmd)
    return (cmd >= cmd_min).float() * torch.clamp(v - v_floor, min=0.0, max=v_ceiling - v_floor)


def stance_retraction(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    max_rate: float = 2.0,
    contact_force: float = 10.0,
    body_cfg: SceneEntityCfg | None = None,
    wheel_radius: float = 0.086,
    slip_scale: float | None = None,
) -> torch.Tensor:
    """Leg propulsion, paid in proportion to :func:`speed_gate`: how much faster
    the body moves than the axles of the wheels on the ground.

    ``mean over contact wheels of clamp(v_base_x - v_axle_x, 0, max_rate)``,
    both along the base x axis. Near its rolling limit a wheel has almost no
    torque left (14 N m x (1 - w/45) minus its losses), so the body can outrun
    the wheels only if a stance leg sweeps its axle BACKWARD while the wheel
    rolls slower than the body (which lowers the joint speed and frees torque).
    Pure rolling scores 0. A leg that sweeps forward on the ground has to
    over-spin its wheel, which brakes, so the gradient leads to lifting the leg
    for the forward swing: a stride, with no clock.

    ``slip_scale`` [m/s] (None = off, needs ``body_cfg`` = the wheel bodies in
    site order): each wheel's pay is scaled by ``grip = exp(-(slip /
    slip_scale)^2)``, ``slip`` the horizontal speed of its contact patch (axle
    velocity + wheel angular velocity x (0, 0, -r), world frame, as
    :func:`stance_wheel_headroom`). A sweep only propels while the wheel rolls
    on the ground; without the gate a locked wheel dragged backward pays the
    same as a rolling one.
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[site_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    assert fh is not None
    in_contact = torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > contact_force  # [B, W]
    v_w = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :]  # [B, W, 3]
    B, W, _ = v_w.shape
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(B, W, 4)
    v_b = quat_apply_inverse(quat.reshape(-1, 4), v_w.reshape(-1, 3)).view(B, W, 3)
    v_base = asset.data.root_link_lin_vel_b[:, 0:1]
    retract = torch.clamp(v_base - v_b[..., 0], min=0.0, max=max_rate) * in_contact.float()
    if slip_scale is not None:
        if body_cfg is None:
            raise ValueError("stance_retraction: slip_scale needs body_cfg (the wheel bodies)")
        w_wheel = asset.data.body_link_ang_vel_w[:, body_cfg.body_ids, :]  # [B, W, 3]
        down = torch.zeros_like(w_wheel)
        down[..., 2] = -wheel_radius
        v_patch = v_w + torch.cross(w_wheel, down, dim=-1)
        retract = retract * torch.exp(-torch.square(torch.norm(v_patch[..., :2], dim=-1) / slip_scale))
    n = in_contact.float().sum(dim=1).clamp(min=1.0)
    return speed_gate(env, command_name, v0, v1) * retract.sum(dim=1) / n


def trot_gait(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    std: float = 0.05,
    max_err: float = 0.2,
) -> torch.Tensor:
    """Diagonal-trot guidance, paid in proportion to :func:`speed_gate`.

    The fast-gait counterpart of :func:`bound_gait` on the diagonal pairing
    (FL-RR, FR-RL; the :func:`lateral_trot_sync` kernel): one diagonal pair
    swings while the other rolls and pushes, so two opposite corners are always
    on the ground and the robot keeps grip against roll, slip and yaw. Pure
    rolling (all four down for seconds) scores ~0, as does a bound. In [0, 1].

    ``std`` 0.05 (``lateral_trot_sync`` uses 0.1): with 0.1 s air/contact
    times a bound still scored 0.45 against a trot's 1.0 at 0.1; at 0.05 a
    bound with 0.2 s phases scores ~0.002.
    """
    return speed_gate(env, command_name, v0, v1) * _diagonal_trot_kernel(env.scene[sensor_name], std, max_err)


def flight_penalty(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    max_air_wheels: int = 2,
) -> torch.Tensor:
    """Wheels off the ground beyond ``max_air_wheels``: 0 while at least two
    wheels touch, 1 with three up, 2 with all four up (a bound's flight phase).
    Not speed-gated: a trot, a step-up and lateral stepping never need more
    than two wheels up. ``[B]`` in [0, 4 - max_air_wheels]."""
    contact: ContactSensor = env.scene[sensor_name]
    air = contact.data.current_air_time
    assert air is not None
    n_air = (air > 0.0).float().sum(dim=1)
    return torch.clamp(n_air - float(max_air_wheels), min=0.0)


def _wheels_up(env: "ManagerBasedRlEnv", sensor_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """``(up [B, 4] bool, diagonal [B] bool)``: wheels off the ground (order FL,
    FR, RL, RR) and whether exactly one diagonal pair (FL-RR or FR-RL) is up."""
    contact: ContactSensor = env.scene[sensor_name]
    air = contact.data.current_air_time
    assert air is not None
    up = air > 0.0
    fl, fr, rl, rr = up.unbind(dim=1)
    diagonal = (fl & rr & ~fr & ~rl) | (fr & rl & ~fl & ~rr)
    return up, diagonal


def diagonal_swing(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    flight_terrains: tuple[str, ...] = (),
    flight_v0: float = 4.5,
    flight_v1: float = 5.5,
) -> torch.Tensor:
    """1 while exactly one diagonal pair (FL-RR or FR-RL) is in the air, paid in
    proportion to :func:`speed_gate`: the swing phase of a trot, scored per step.

    ``flight_terrains``: on those columns, all four wheels up also pays, in
    proportion to :func:`sprint_gate` (``flight_v0`` -> ``flight_v1``): the
    flight phase of a flying trot, which otherwise scores 0 here. The default
    ``()`` leaves the term unchanged.

    The per-step counterpart of :func:`trot_gait`, whose air/contact-time kernel
    pays only for an almost exact trot (``std`` 0.05): model_12900 and
    model_15800 earned 0.07-0.18 /s from it at speed while bounding with three or
    four wheels up 66-72 % of the time, so it gave no gradient out of the bound.
    Here every step with a diagonal pair swinging pays. A bound (front or rear
    pair up), a pace, flight (all up) and rolling (all down) score 0. In [0, 1].
    """
    up, diagonal = _wheels_up(env, sensor_name)
    pay = diagonal.float()
    if flight_terrains:
        flight = up.all(dim=1).float()
        pay = pay + sprint_gate(env, command_name, flight_v0, flight_v1, flight_terrains) * flight
    return speed_gate(env, command_name, v0, v1) * pay


def non_diagonal_lift(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    """1 while exactly two wheels are up and they are NOT a diagonal pair: the
    front or rear pair (bound, gallop), or one side (pace). Flight phases (three
    or four up) are :func:`flight_penalty`'s. Not speed-gated: the robot never
    needs these patterns, and in the sim2sim evals they carry the gallop-like
    strides that pitch and yaw the base. In {0, 1}."""
    up, diagonal = _wheels_up(env, sensor_name)
    return ((up.sum(dim=1) == 2) & ~diagonal).float()


def stance_width(
    env: "ManagerBasedRlEnv",
    site_cfg: SceneEntityCfg,
    min_half_width: float = 0.15,
    scale: float = 0.05,
) -> torch.Tensor:
    """``sum over wheels of max(0, min_half_width - |y_b|) / scale``: each axle's
    distance from the body's centre line (base frame y), charged only when it
    is closer than ``min_half_width`` [m].

    The default stance puts the axles 0.1975 m out (39.5 cm track). In sim2sim
    model_12900 and model_15800 ran 3-5.5 m/s on a 17-21 cm track, every hip
    turned 9-22 deg inward, which halves the roll support; ``joint_deviation_hip``
    (-0.1 /rad) charged that ~0.1 /s against ~3 /s of progress reward, and
    ``joint_pos_penalty`` fades 90 % at speed. Only narrowing pays here: a wider
    stance, a turn or a side step is free. Not speed-gated."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[site_cfg.name]
    p = asset.data.site_pos_w[:, site_cfg.site_ids, :] - asset.data.root_link_pos_w.unsqueeze(1)
    B, W, _ = p.shape
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(B, W, 4)
    y = quat_apply_inverse(quat.reshape(-1, 4), p.reshape(-1, 3)).view(B, W, 3)[..., 1]
    return (torch.clamp(min_half_width - y.abs(), min=0.0) / scale).sum(dim=1)


def stance_wheel_headroom(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    site_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    body_cfg: SceneEntityCfg,
    v0: float = 3.2,
    v1: float = 4.2,
    wheel_radius: float = 0.086,
    slip_scale: float = 0.5,
    contact_force: float = 10.0,
    speed_ratio_power: float = 0.0,
) -> torch.Tensor:
    """Driving-torque headroom of the wheels on the ground, paid in proportion to
    :func:`speed_gate`: ``mean over contact wheels of (1 - |w| / w_nl) * grip``.

    All forward thrust reaches the ground through the wheel motors (force =
    wheel torque / r), and a DcMotor's driving torque falls as
    ``sat * (1 - |w| / w_nl)`` with the joint speed ``w`` (wheel relative to its
    calf, ``w_nl`` = 45 rad/s). A wheel rolling near its no-load speed has no
    torque left, so a leg sweeping it backward adds nothing; past the rolling
    limit a stance wheel has to turn SLOWER relative to its calf while the leg
    carries it back, so the motor keeps torque to push. In sim2sim model_12900
    and model_15800 held their stance wheels at 33-35 rad/s at every speed from
    4 to 5.5 m/s: 3.1-3.5 of 14 N m available, ~90 % of it used, 35-44 N of
    thrust in total.

    ``grip = exp(-(slip / slip_scale)^2)`` with ``slip`` the horizontal speed of
    the contact patch (axle velocity + wheel angular velocity x (0, 0, -r) in
    the world frame): a locked wheel skidding along scores ~0, so headroom pays
    only with the wheel holding the ground. :func:`stance_retraction` pays the
    leg's backward sweep; this pays keeping the torque to make it count.

    ``speed_ratio_power`` (0 = off): also scale by ``clip(v_x / cmd_x, 0, 1) ** p``
    (base-frame forward speed). The command gate alone pays slow wheels under a
    fast command, i.e. for falling behind it: in SprintTrotWide the term rose
    0.058 -> 0.086 while the speed cap fell 4.7 -> 3.7. In [0, 1]."""
    asset: Entity = env.scene[site_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    assert fh is not None
    in_contact = (torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > contact_force).float()  # [B, W]
    w = asset.data.joint_vel[:, wheel_cfg.joint_ids]
    vnl, _ = _reserve_bounds(env, asset, wheel_cfg.joint_ids)
    head = torch.clamp(1.0 - w.abs() / vnl, min=0.0, max=1.0)
    v_axle = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :]  # [B, W, 3]
    w_wheel = asset.data.body_link_ang_vel_w[:, body_cfg.body_ids, :]  # [B, W, 3]
    down = torch.zeros_like(w_wheel)
    down[..., 2] = -wheel_radius
    v_patch = v_axle + torch.cross(w_wheel, down, dim=-1)
    grip = torch.exp(-torch.square(torch.norm(v_patch[..., :2], dim=-1) / slip_scale))
    n = in_contact.sum(dim=1).clamp(min=1.0)
    out = speed_gate(env, command_name, v0, v1) * (head * grip * in_contact).sum(dim=1) / n
    if speed_ratio_power > 0.0:
        cmd_x = env.command_manager.get_command(command_name)[:, 0]
        ratio = asset.data.root_link_lin_vel_b[:, 0] * torch.sign(cmd_x) / cmd_x.abs().clamp(min=1e-3)
        out = out * torch.clamp(ratio, min=0.0, max=1.0) ** speed_ratio_power
    return out


def relaxed_log_barrier(z: torch.Tensor, delta: float | torch.Tensor) -> torch.Tensor:
    """``log z`` for ``z > delta``, else ``log delta - ((z - 2 delta) / delta)^2 / 2 + 1/2``.

    Relaxed log barrier (HOUND barrier style rewards, ICRA 2025): equal to
    ``log z`` inside the band, continued by a quadratic (same value and slope at
    ``z = delta``) so it stays finite and keeps a gradient once ``z <= 0``."""
    delta = torch.as_tensor(delta, dtype=z.dtype, device=z.device)
    quad = torch.log(delta) - 0.5 * (torch.square((z - 2.0 * delta) / delta) - 1.0)
    return torch.where(z > delta, torch.log(torch.maximum(z, delta)), quad)


def track_lin_vel_x_barrier(
    env: "ManagerBasedRlEnv",
    command_name: str,
    margin: float = 0.3,
    delta_under: float = 0.15,
    delta_over: float = 0.2,
    v0: float = 2.0,
    v1: float = 3.0,
    max_cost: float = 30.0,
    exclude_sprint: bool = True,
) -> torch.Tensor:
    """Barrier cost on the forward speed error, ``>= 0`` (use a negative weight):
    ``log(margin) - B(margin - |e|; delta)`` with ``e = (v_x - cmd_x) sign(cmd_x)``,
    clipped at ``max_cost`` and paid in proportion to :func:`speed_gate` (v0, v1).

    Zero at exact tracking, ~1.1 at 0.2 m/s off, then quadratic outside the
    ``margin`` band. The exp tracking kernels scale their std with the command
    (0.4 cmd), so at 5 m/s a 0.5 m/s miss still pays 94 % and slowing down cost
    less than the speed-scaled stance and flight penalties it saved. The smaller
    ``delta_under`` makes falling behind steeper than overshooting. Sprint-lane
    envs (commands above the cap that the robot is not expected to reach) are
    exempt when ``exclude_sprint``."""
    asset: Entity = env.scene["robot"]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    e = (asset.data.root_link_lin_vel_b[:, 0] - cmd_x) * torch.sign(cmd_x)
    z = margin - e.abs()
    delta = torch.where(e < 0, torch.full_like(e, delta_under), torch.full_like(e, delta_over))
    cost = torch.clamp(math.log(margin) - relaxed_log_barrier(z, delta), min=0.0, max=max_cost)
    gate = speed_gate(env, command_name, v0, v1)
    if exclude_sprint:
        sprint = getattr(env.command_manager.get_term(command_name), "is_sprint_env", None)
        if sprint is not None:
            gate = gate * (~sprint).float()
    return gate * cost


def track_vel_barrier(
    env: "ManagerBasedRlEnv",
    command_name: str,
    axis: str,
    margin: float,
    delta: float,
    max_cost: float = 30.0,
    speed_gain: float = 0.0,
    speed_ref: float = 3.0,
) -> torch.Tensor:
    """Barrier cost on the lateral (``axis="y"``, body vy) or yaw-rate
    (``axis="yaw"``, body wz) tracking error, ``>= 0`` (use a negative weight):
    ``log(margin) - B(margin - |e|; delta)`` with :func:`relaxed_log_barrier`,
    clipped at ``max_cost``. Every env, every speed: a zero command charges
    drift, so a straight run is charged for wandering off its heading.

    ``speed_gain`` scales the cost by ``1 + speed_gain * |cmd_x| / speed_ref``
    (0 = off): the same heading error moves the robot off its line in
    proportion to its speed (model_19000, 100 m dash: yaw-rate RMS 0.07 / 0.20
    / 0.71 rad/s at 3 / 5 / 6 m/s).

    The exp kernels pay most of their reward far from the command (yaw:
    std 0.4 |cmd|, at least 0.1; lateral: std 0.5 on a 0.5 m/s range):
    model_19000 kept ~half of ``track_ang_vel_z`` with yaw RMS 0.51 rad/s on a
    +-1 rad/s turn at 5 m/s, and lateral errors near 65 % of the command."""
    asset: Entity = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    if axis == "y":
        e = asset.data.root_link_lin_vel_b[:, 1] - cmd[:, 1]
    elif axis == "yaw":
        e = asset.data.root_link_ang_vel_b[:, 2] - cmd[:, 2]
    else:
        raise ValueError(f"axis must be 'y' or 'yaw', got {axis!r}")
    z = margin - e.abs()
    cost = torch.clamp(math.log(margin) - relaxed_log_barrier(z, delta), min=0.0, max=max_cost)
    if speed_gain:
        cost = cost * (1.0 + speed_gain * cmd[:, 0].abs() / speed_ref)
    return cost


def wheel_air_time(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    max_air: float = 0.25,
) -> torch.Tensor:
    """Mean wheel air time, clamped at ``max_air`` s, paid in proportion to
    :func:`speed_gate`: the swing half of a stride (the counterpart of
    :func:`stance_retraction`). Bounded so holding wheels up earns nothing
    extra past ``max_air``. In [0, max_air]."""
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    assert air is not None
    return speed_gate(env, command_name, v0, v1) * torch.clamp(air, max=max_air).mean(dim=1)


def speed_gap_closing(
    env: "ManagerBasedRlEnv",
    command_name: str,
    max_rate: float = 10.0,
) -> torch.Tensor:
    """How fast the forward speed gap to the CURRENT command shrinks [m/s^2]:
    ``(|cmd_x - v_x(t-1)| - |cmd_x - v_x(t)|) / dt``, clipped to ``+-max_rate``.

    Both gaps use this step's command, so the sum over a command segment
    telescopes to (gap at its start - gap at its end): overshooting and coming
    back nets nothing, and the term cannot be farmed by oscillating. What it
    adds is timing: with discounting, closing the gap in 1 s is worth more
    than in 2 s. In the exam envs of SprintTrotExam (model_19000, cap 5) the
    forward error was 1.30 m/s in the first second after a command change,
    0.53 in the next and 0.32 once settled, and the speed-scaled exp kernels
    (std 0.4 |cmd|, 2 m/s at 5 m/s) pay ~70 % of their reward at that 1.3 m/s
    miss. Zero on an episode's first step (the previous speed is the last
    episode's). State: ``env._xt_gap_prev_vx``."""
    asset: Entity = env.scene["robot"]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    prev = getattr(env, "_xt_gap_prev_vx", None)
    if prev is None or prev.shape != vx.shape:
        prev = vx.clone()
    rate = ((cmd_x - prev).abs() - (cmd_x - vx).abs()) / env.step_dt
    rate = torch.where(env.episode_length_buf <= 1, torch.zeros_like(rate), rate)
    env._xt_gap_prev_vx = vx.clone()
    return torch.clamp(rate, -max_rate, max_rate)


def push_recovery_lateral(
    env: "ManagerBasedRlEnv",
    command_name: str,
    event_name: str = "push_force",
    window_s: float = 1.0,
    max_err: float = 3.0,
) -> torch.Tensor:
    """``(v_y - cmd_y)^2`` (body frame) while a push acts and for ``window_s``
    after it ends, else 0 (use a negative weight).

    A blind policy cannot see how far a push moved it, only the sideways
    velocity it left; the sooner that is cancelled the smaller the drift.
    model_19000 at 4 m/s on the course: 250 N for 0.1 s moved it 2.0 m
    sideways (0.4 m at 1-2 m/s), 0.2 s up to 4.8 m, with the heading
    recovered in ~0.45 s. The always-on lateral barrier (-0.05) is linear far
    from the command, so it barely grows with the push."""
    from .domain_randomization import time_since_push  # noqa: PLC0415 (no cycle at import)

    t = time_since_push(env, event_name)
    asset: Entity = env.scene["robot"]
    cmd_y = env.command_manager.get_command(command_name)[:, 1]
    e = torch.clamp((asset.data.root_link_lin_vel_b[:, 1] - cmd_y).abs(), max=max_err)
    if t is None:
        return torch.zeros_like(e)
    return torch.where(t <= window_s, e * e, torch.zeros_like(e))


_LEG_JOINTS_CFG = SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"))


def leg_power_low_speed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    mass_kg: float = 22.9,
    min_speed: float = 0.5,
    asset_cfg: SceneEntityCfg = _LEG_JOINTS_CFG,
) -> torch.Tensor:
    """Leg (hip, thigh, calf) mechanical power as a cost of transport,
    ``sum |tau qdot| / (m g max(|cmd_xy|, min_speed))``, times
    ``1 - speed_gate(v0, v1)``: full below ``v0``, gone above ``v1``, where the
    legs are needed to go faster than the wheels can (use a negative weight).

    At the same speed model_19000 spends 5 % more than model_16200 (CoT 0.585
    vs 0.556 at 4.4 m/s), all of it in the thighs and calves; at a 3 m/s
    command its legs already take 0.081 of a 0.464 CoT against 0.019 for
    16200, which rolls. ``energy_eff`` (all 16 joints, inside an exp) moves by
    ~0.03 /s for that difference."""
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids]
    power = torch.abs(tau * w).sum(dim=1)
    v_cmd = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    cot = power / (mass_kg * 9.81 * torch.clamp(v_cmd, min=min_speed))
    return cot * (1.0 - speed_gate(env, command_name, v0, v1))


_CALF_JOINTS_CFG = SceneEntityCfg("robot", joint_names=(".*_calf_joint",))


def joint_limit_overrun(
    env: "ManagerBasedRlEnv",
    margin: float = 0.05,
    asset_cfg: SceneEntityCfg = _CALF_JOINTS_CFG,
) -> torch.Tensor:
    """``sum relu(q - (hi - margin)) + relu((lo + margin) - q)`` [rad] against the
    HARD joint range (the model's, not the 0.9-scaled soft range); use a
    negative weight.

    MuJoCo's joint limit is a soft constraint, so the simulated joint passes
    it; the real one hits its end stop. In sim2sim model_21999 drives the rear
    calves past full extension (-0.86 rad) by up to 0.077 rad, 11 % of the time
    at 4.4 m/s and 18-21 % from 4.75 m/s (model_19000: 7-11 % from 5 m/s).
    ``joint_pos_limits`` (-1, linear, every leg joint) took 0.035 /s for it."""
    asset: Entity = env.scene[asset_cfg.name]
    lim = asset.data.joint_pos_limits[:, asset_cfg.joint_ids]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    over = torch.clamp(q - (lim[..., 1] - margin), min=0.0) + torch.clamp((lim[..., 0] + margin) - q, min=0.0)
    return over.sum(dim=1)



def joint_past_default(
    env: "ManagerBasedRlEnv",
    offset: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """``sum relu(q - (q_default + offset))`` [rad]: how far the joints of ``asset_cfg`` are past their default
    position plus ``offset`` (one-sided, positive direction). Use a negative weight.

    The split-VPIES ladder's ``front_thigh_back_stop`` (phase2_split_vpies_progress.md, A8-A10): a front thigh more
    than 25 deg back of its default (0.65 rad + 25 deg = 62.2 deg) carries the front wheel under the belly toward the
    rear wheel on the same side. A10's sprint pay raised the front thigh peak 57.5 -> 60.9 deg and shrank the
    same-side wheel gap 11.8 -> 10.6 cm, so the stop guards that gap while the stroke grows; below it the term is 0."""
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    q0 = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.clamp(q - (q0 + float(offset)), min=0.0).sum(dim=1)

_HIP_JOINTS_CFG = SceneEntityCfg(
    "robot", joint_names=("FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint"), preserve_order=True,
)


def hip_symmetry_avg(
    env: "ManagerBasedRlEnv",
    command_name: str,
    tau_s: float = 1.0,
    dead_zone: float = 0.02,
    max_cmd: float = 0.3,
    asset_cfg: SceneEntityCfg = _HIP_JOINTS_CFG,
) -> torch.Tensor:
    """Left/right hip abduction mismatch of the AVERAGE stance [rad]: an
    exponential mean (time constant ``tau_s``) of ``q_FL + q_FR`` and
    ``q_RL + q_RR`` (the hip axes are mirrored, so a symmetric stance sums to
    zero), ``sum relu(|mean| - dead_zone)``, for (near-)straight commands
    (``|vy_cmd|, |wz_cmd| <= max_cmd``); use a negative weight.

    ``stance_symmetry`` compares the per-step leg targets and fades out from
    3.2 m/s, because in a trot the two sides of a pair are half a stride apart.
    Averaged over ~1 s the stride cancels and only a lopsided stance is left:
    model_21999 in sim2sim at 5 m/s holds the left hips 0.08 rad (front) and
    0.13 rad (rear) further in than the right ones. Needs ``asset_cfg`` in
    FL, FR, RL, RR order. State: ``env._xt_hip_sym_ema`` ``[B, 2]``, restarted
    on an episode's first step."""
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    s = torch.stack((q[:, 0] + q[:, 1], q[:, 2] + q[:, 3]), dim=1)
    ema = getattr(env, "_xt_hip_sym_ema", None)
    if ema is None or ema.shape != s.shape:
        ema = s.clone()
    alpha = min(env.step_dt / max(tau_s, 1e-6), 1.0)
    ema = torch.where((env.episode_length_buf <= 1).unsqueeze(1), s, ema + alpha * (s - ema))
    env._xt_hip_sym_ema = ema
    cmd = env.command_manager.get_command(command_name)
    straight = (cmd[:, 1].abs() <= max_cmd) & (cmd[:, 2].abs() <= max_cmd)
    return torch.clamp(ema.abs() - dead_zone, min=0.0).sum(dim=1) * straight.float()


_TERRAIN_SCALED_INNER: dict[str, object] = {}


def terrain_scaled(
    env: "ManagerBasedRlEnv",
    _inner: str,
    _gains: dict[str, float],
    **inner_params,
) -> torch.Tensor:
    """``inner(env, **inner_params) * gain[terrain column]``.

    ``_gains`` maps sub-terrain names to a factor (missing names: 1). Columns
    are the generator's sub-terrains in order, which holds in curriculum mode
    only; without a curriculum terrain (play, flat scenes) the factor is 1.
    ``_inner`` is the dotted ``module.function`` of the wrapped term, as in
    :func:`speed_relaxed`."""
    fn = _TERRAIN_SCALED_INNER.get(_inner)
    if fn is None:
        mod, name = _inner.rsplit(".", 1)
        fn = getattr(importlib.import_module(mod), name)
        _TERRAIN_SCALED_INNER[_inner] = fn
    out = fn(env, **inner_params)
    terrain = getattr(env.scene, "terrain", None)
    gen = getattr(getattr(env.cfg.scene, "terrain", None), "terrain_generator", None)
    if terrain is None or gen is None or not gen.curriculum or getattr(terrain, "terrain_types", None) is None:
        return out
    tables = getattr(env, "_xt_terrain_gain_tables", None)
    if tables is None:
        tables = env._xt_terrain_gain_tables = {}
    key = tuple(sorted(_gains.items()))
    gains = tables.get(key)
    if gains is None:
        names = list(gen.sub_terrains.keys())
        unknown = set(_gains) - set(names)
        if unknown:
            raise ValueError(f"terrain_scaled gains {sorted(unknown)} not in sub_terrains {names}")
        gains = tables[key] = torch.tensor([float(_gains.get(n, 1.0)) for n in names], device=out.device)
    return out * gains[terrain.terrain_types.long()]


def track_lin_vel_x_transient(
    env: "ManagerBasedRlEnv",
    command_name: str,
    window_s: float = 2.0,
    min_cmd: float = 0.5,
    max_err: float = 3.0,
) -> torch.Tensor:
    """``|cmd_x - v_x|`` [m/s] during the first ``window_s`` after a twist
    resample (which includes an episode's start, from standing) while
    ``|cmd_x| >= min_cmd``, else 0; use a negative weight.

    The exp tracking kernels pay most of their reward far from a high command
    (std up to 2.4 m/s), so the first second after a command step is cheap to
    spend catching up. ``speed_gap_closing`` (SprintTrotSteady) paid the rate
    the gap shrinks: it telescopes over a segment, a potential difference, so
    the optimal policy is unchanged and it did not speed anything up (3->5 m/s
    rise 0.92 s at model_19000, 1.68 s at 21999, 1.80 s at 24900). This term
    charges the time spent away from the command instead, so reaching it
    sooner is strictly better; overshoot is charged the same as lag."""
    asset: Entity = env.scene["robot"]
    term = env.command_manager.get_term(command_name)
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    since = getattr(term, "time_since_resample", None)
    if since is None:
        return torch.zeros_like(cmd_x)
    e = torch.clamp((cmd_x - asset.data.root_link_lin_vel_b[:, 0]).abs(), max=max_err)
    active = (since <= window_s) & (cmd_x.abs() >= min_cmd)
    return e * active.float()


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


# --------------------------------------------------------------------------- #
# Stride terms: longer stroke, faster strides, taller body, thigh/calf torque
# use capped near the DcMotor curve.
# --------------------------------------------------------------------------- #
def _stride_state(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    contact_force: float = 10.0,
    min_air_steps: int = 2,
) -> dict:
    """Per-leg stride events of this step, computed once per step and shared.

    Contact: any force-history sample of the wheel above ``contact_force``
    (as :func:`stance_retraction`). ``x``: axle position along the base x axis
    relative to the base origin. A leg enters swing only after
    ``min_air_steps`` policy steps in a row without contact (liftoff event);
    a shorter loss of contact is a bounce and leaves the stance running (on
    model_33196 at 3 m/s a quarter of the raw contact cycles were 0.04 s).
    At touchdown (first contact in swing) the axle x and time are stored. At
    liftoff the stance ``stroke`` = x(touchdown) - x(last step in contact)
    [m]: how far the leg swept the axle backward under the body on the ground.
    At the next touchdown the stride ``period`` [s] is the time since the
    previous touchdown and ``prev_stroke`` the stroke of the stance in between.
    State restarts at every episode start (no event until a full stance).

    Also at liftoff the ``stance`` [s]: from the touchdown step to the last
    step in contact, both included (so one contact step is ``step_dt``).

    Returns ``{"liftoff", "touchdown": [B, 4] bool, "stroke", "stance", "period",
    "prev_stroke": [B, 4]}`` (values are 0 where the event did not happen).
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse

    step = int(env.common_step_counter)
    cache = getattr(env, "_xt_stride_cache", None)
    if cache is not None and cache["step"] == step:
        return cache["out"]
    asset: Entity = env.scene[site_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    assert fh is not None
    contact = torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > contact_force  # [B, 4]
    B, W = contact.shape
    rel = asset.data.site_pos_w[:, site_cfg.site_ids, :] - asset.data.root_link_pos_w[:, None, :]
    quat = asset.data.root_link_quat_w[:, None, :].expand(B, W, 4).reshape(-1, 4)
    x = quat_apply_inverse(quat, rel.reshape(-1, 3)).view(B, W, 3)[..., 0]
    now = (env.episode_length_buf.float() * env.step_dt)[:, None].expand(B, W)
    nan = torch.full_like(x, float("nan"))
    zero = torch.zeros_like(x)

    st = getattr(env, "_xt_stride", None)
    if st is None or st["swing"].shape != contact.shape:
        st = {"swing": torch.zeros_like(contact), "air": torch.zeros_like(x),
              "td_x": nan.clone(), "td_t": nan.clone(), "stroke": nan.clone(), "last_x": nan.clone()}
    fresh = (env.episode_length_buf <= 1)[:, None].expand(B, W)
    for k in ("td_x", "td_t", "stroke", "last_x"):
        st[k] = torch.where(fresh, nan, st[k])
    st["swing"] = torch.where(fresh, torch.zeros_like(contact), st["swing"])
    st["air"] = torch.where(fresh, zero, st["air"])
    # An episode started mid-stride from a reference (commands.ReferenceStateInitCommand)
    # carries each leg's time since its reference touchdown: the stride clock
    # starts there (touchdown at t = -age) instead of waiting for a touchdown.
    seed = getattr(env, "_xt_rsi_td_age", None)
    if seed is not None and seed.shape == x.shape:
        st["td_t"] = torch.where(fresh & torch.isfinite(seed), -seed, st["td_t"])

    air = torch.where(contact, zero, st["air"] + 1.0)
    liftoff = ~st["swing"] & (air >= min_air_steps)
    touchdown = st["swing"] & contact

    stroke_now = torch.where(liftoff, st["td_x"] - st["last_x"], nan)
    lift_ok = liftoff & torch.isfinite(stroke_now)
    stance_now = now - air * env.step_dt - st["td_t"] + env.step_dt  # last contact step - touchdown step + 1 step
    stance_ok = lift_ok & torch.isfinite(stance_now)
    period_now = torch.where(touchdown, now - st["td_t"], nan)
    td_ok = touchdown & torch.isfinite(period_now) & torch.isfinite(st["stroke"])
    out = {
        "liftoff": lift_ok,
        "touchdown": td_ok,
        "stroke": torch.where(lift_ok, stroke_now, zero),
        "stance": torch.where(stance_ok, stance_now, zero),
        "period": torch.where(td_ok, period_now, zero),
        "prev_stroke": torch.where(td_ok, st["stroke"], zero),
    }
    st["stroke"] = torch.where(liftoff, stroke_now, st["stroke"])
    st["td_x"] = torch.where(touchdown, x, st["td_x"])
    st["td_t"] = torch.where(touchdown, now, st["td_t"])
    st["last_x"] = torch.where(contact, x, st["last_x"])
    st["swing"] = (st["swing"] | liftoff) & ~touchdown
    st["air"] = air
    env._xt_stride = st
    env._xt_stride_cache = {"step": step, "out": out}
    return out


def stride_stroke_length(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    command_name: str,
    min_stroke: float,
    max_stroke: float,
    v0: float = 3.2,
    v1: float = 4.2,
) -> torch.Tensor:
    """Longer strokes: at each liftoff, ``clamp(stroke - min_stroke, 0,
    max_stroke - min_stroke)`` [m] summed over legs, divided by the step time
    so that one stride pays ``weight x excess stroke`` (the reward manager
    multiplies by dt), paid in proportion to :func:`speed_gate`.

    Event-paid like legged_gym's ``feet_air_time`` (Rudin et al. 2022), which
    rewards long steps at touchdown. Only the part of the stroke above
    ``min_stroke`` pays, so short shuffling strokes earn nothing, and the cap
    stops a sweep to the joint limit from paying more. Speed = stride length x
    stride frequency; quadrupeds lengthen the stride with speed in the trot and
    the gallop (Heglund & Taylor, J Exp Biol 138, 1988). :func:`stance_retraction`
    pays the product (backward sweep speed); this pays the length."""
    s = _stride_state(env, sensor_name, site_cfg)
    excess = torch.clamp(s["stroke"] - min_stroke, min=0.0, max=max_stroke - min_stroke)
    pay = (excess * s["liftoff"].float()).sum(dim=1) / env.step_dt
    return speed_gate(env, command_name, v0, v1) * pay


def stance_duration(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    command_name: str,
    ref_stance: float,
    min_stance: float,
    min_stroke: float,
    v0: float = 3.2,
    v1: float = 4.2,
) -> torch.Tensor:
    """Shorter stances with a full stroke: at each liftoff,
    ``clamp((ref_stance - stance) / (ref_stance - min_stance), 0, 1)`` summed
    over legs, divided by the step time (one stance pays ``weight x`` its
    shortening), paid in proportion to :func:`speed_gate`.

    Only a stance that swept at least ``min_stroke`` counts, so a quick touch
    without a stroke earns nothing. With the wheels near their top speed the
    body speed is about ``rim speed + stroke / stance``: at a capped stroke a
    faster stride needs a shorter stance, not a longer one or a longer flight.
    ``stance`` comes from :func:`_stride_state` (20 ms resolution)."""
    s = _stride_state(env, sensor_name, site_cfg)
    ok = s["liftoff"] & (s["stance"] > 0.0) & (s["stroke"] >= min_stroke)
    gain = torch.clamp((ref_stance - s["stance"]) / max(ref_stance - min_stance, 1e-6), min=0.0, max=1.0)
    pay = (gain * ok.float()).sum(dim=1) / env.step_dt
    return speed_gate(env, command_name, v0, v1) * pay


def stride_frequency(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    command_name: str,
    ref_period: float,
    min_period: float,
    min_stroke: float,
    v0: float = 3.2,
    v1: float = 4.2,
) -> torch.Tensor:
    """Faster strides: at each touchdown, ``clamp((ref_period - period) /
    (ref_period - min_period), 0, 1)`` summed over legs, divided by the step
    time (one stride pays ``weight x`` its shortening), paid in proportion to
    :func:`speed_gate`.

    A stride counts only if the stance before it swept at least ``min_stroke``,
    so quick shuffles with no stroke earn nothing: the frequency has to come
    with a real stroke. ``period`` is touchdown to touchdown of the same leg.
    Within a trot quadrupeds raise stride frequency almost linearly with speed
    (x1.55 up to the trot-gallop transition, Heglund & Taylor 1988)."""
    s = _stride_state(env, sensor_name, site_cfg)
    ok = s["touchdown"] & (s["prev_stroke"] >= min_stroke)
    gain = torch.clamp((ref_period - s["period"]) / max(ref_period - min_period, 1e-6), min=0.0, max=1.0)
    pay = (gain * ok.float()).sum(dim=1) / env.step_dt
    return speed_gate(env, command_name, v0, v1) * pay


def base_height_moving(
    env: "ManagerBasedRlEnv",
    height_sensor_name: str,
    command_name: str,
    target: float,
    std: float,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Taller body while moving: ``exp(-((h - target) / std)^2)`` with ``h`` the
    base height above the terrain (mean of the ``height_sensor_name`` rays),
    for envs with a planar or yaw command above ``command_threshold``,
    upright-gated as :func:`base_height_command`. In [0, 1].

    A taller stance lengthens the arc an axle sweeps for the same thigh swing
    and lifts the swing wheel clear. The target must leave knee travel: on the
    dhav1w model the base stands 0.440 m at the default pose, 0.488 m at a
    -1.10 rad calf and 0.510 m at -0.90 (calf limit -0.86)."""
    asset: Entity = env.scene[asset_cfg.name]
    h = env.scene[height_sensor_name].data.heights.mean(dim=1)
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.norm(cmd[:, :2], dim=1) > command_threshold) | (cmd[:, 2].abs() > command_threshold)
    upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return torch.exp(-torch.square((h - target) / std)) * moving.float() * upright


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
    avail = torch.minimum(sat * (1.0 - along / vnl), eff)
    avail = _measured_torque_avail(asset, joint_ids, tau, dq, avail)
    return torch.clamp(tau.abs() / avail.clamp(min=1e-3), max=1.0)


def _measured_torque_avail(asset: Entity, joint_ids, tau, dq, avail):
    """``avail`` with the columns of measured-curve actuators
    (:class:`MeasuredDcMotorActuator`) replaced by the limit that actuator
    applies in the direction of ``tau``: the curve (with this env's scatter)
    when motoring, its braking limit when braking."""
    from xterra_loco.mjlab.actuator import MeasuredDcMotorActuator, measured_torque_limit  # noqa: PLC0415

    measured = [a for a in asset.actuators if isinstance(a, MeasuredDcMotorActuator)]
    if not measured:
        return avail
    n = asset.data.qfrc_actuator.shape[1]
    cols = torch.arange(n, device=tau.device)[joint_ids] if isinstance(joint_ids, slice) else torch.as_tensor(
        joint_ids, device=tau.device
    )
    pos = {int(j): i for i, j in enumerate(cols.tolist())}
    avail = avail.clone()
    curve = MeasuredDcMotorActuator._curve
    for a in measured:
        local = [k for k, j in enumerate(a.target_ids) if int(j) in pos]
        if not local:
            continue
        out = [pos[int(a.target_ids[k])] for k in local]
        w = dq[:, out]
        motor = measured_torque_limit(
            w, *curve, a.curve_ratio[:, local], a.torque_scale[:, local], a.speed_scale[:, local]
        )
        flim = a.force_limit[:, local] if torch.is_tensor(a.force_limit) else torch.full_like(motor, float(a.cfg.effort_limit))
        brake = a.brake_mix[:, local] * motor + (1.0 - a.brake_mix[:, local]) * flim
        motoring = torch.sign(tau[:, out]) * w >= 0.0
        avail[:, out] = torch.minimum(torch.where(motoring, motor, brake), flim)
    return avail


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


def calf_speed_soft_limit(
    env: "ManagerBasedRlEnv",
    no_load_speed: float,
    soft_limit: float = 0.85,
    command_name: str = "twist",
    v0: float = 4.2,
    v1: float = 5.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Calf speed above ``soft_limit`` of its no-load speed, as ``mean over
    joints of (relu(|dq| / no_load_speed - soft) / (1 - soft))^2`` in [0, 1],
    under :func:`speed_gate` (``v0 -> v1``). Use a negative weight.

    At a 6.5 m/s command model_35900 ran its calves at p90 0.93 (stance) and
    0.87 (swing) of 9.52 rad/s (``torque_speed_probe.py``): the front knees
    flex and re-extend in stance to hold the body height (0.45 rad travel,
    braking power), the rear knees push (+0.33 rad) and fold back 0.72 rad in a
    0.12 s swing at 8.4 rad/s. The thighs ran 3.8-6.6 rad/s of 19. A faster
    stride on the same gait needs ~10-12 rad/s of calf, past the motor, so this
    term moves work from the calf to the thigh. It also keeps torque in
    reserve: on the DC curve a calf near no-load speed has almost none left
    for a landing or a push."""
    asset: Entity = env.scene[asset_cfg.name]
    frac = asset.data.joint_vel[:, asset_cfg.joint_ids].abs() / float(no_load_speed)
    over = torch.clamp(frac - float(soft_limit), min=0.0) / max(1.0 - float(soft_limit), 1e-6)
    return speed_gate(env, command_name, v0, v1) * torch.square(over).mean(dim=1)


def joint_speed_over_no_load(
    env: "ManagerBasedRlEnv",
    scale: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Joint speed past the motor's no-load speed, ``sum over joints of
    (relu(|dq| / v_nl - 1) / scale)^2``, with ``v_nl`` each joint's actuator
    ``velocity_limit``, or its ``no_load_speed`` when it has one (the measured
    curve's zero-torque speed, :class:`MeasuredDcMotorActuatorCfg`: knee 12.15,
    the speed xTerra's joint-speed check uses). Use a negative weight.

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
                vnl[jid] = float(getattr(a.cfg, "no_load_speed", a.cfg.velocity_limit))
        idx = torch.arange(n, device=env.device) if key == "all" else torch.as_tensor(jids, device=env.device)
        cache[key] = vnl[idx]
    frac = asset.data.joint_vel[:, jids].abs() / cache[key]
    over = torch.clamp(frac - 1.0, min=0.0) / float(scale)
    return torch.square(over).sum(dim=1)


def speed_relaxed_two_stage(
    env: "ManagerBasedRlEnv",
    _inner: str,
    _cmd: str = "twist",
    _v0: float = 3.2,
    _v1: float = 4.2,
    _relax: float = 0.5,
    _v2: float = 5.0,
    _v3: float = 5.5,
    _relax2: float = 0.0,
    **inner_params,
) -> torch.Tensor:
    """:func:`speed_relaxed` with a second fade: ``inner * (1 - _relax *
    gate(_v0, _v1) - _relax2 * gate(_v2, _v3))``, so a term relaxed over the
    rolling-to-legs handover can be relaxed further at sprint speed only."""
    fn = _SPEED_RELAXED_INNER.get(_inner)
    if fn is None:
        mod, name = _inner.rsplit(".", 1)
        fn = getattr(importlib.import_module(mod), name)
        _SPEED_RELAXED_INNER[_inner] = fn
    scale = 1.0 - _relax * speed_gate(env, _cmd, _v0, _v1) - _relax2 * speed_gate(env, _cmd, _v2, _v3)
    return fn(env, **inner_params) * scale


def sprint_gate(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v0: float,
    v1: float,
    terrains: tuple[str, ...] = ("flat",),
) -> torch.Tensor:
    """``[B]`` in [0, 1]: :func:`speed_gate` on the commanded vx, times the
    ``terrains`` column mask (0 off those columns, and 0 without a curriculum
    terrain, i.e. in play)."""
    return speed_gate(env, command_name, v0, v1) * _terrain_mask(env, terrains).float()


def speed_terrain_relaxed(
    env: "ManagerBasedRlEnv",
    _inner: str,
    _cmd: str = "twist",
    _v0: float = 4.5,
    _v1: float = 5.5,
    _relax: float = 1.0,
    _terrains: tuple[str, ...] = ("flat",),
    **inner_params,
) -> torch.Tensor:
    """``inner * (1 - _relax * sprint_gate)``: :func:`speed_relaxed`, but only on
    the ``_terrains`` columns. ``_inner`` and the pass-through params work as in
    :func:`speed_relaxed`."""
    fn = _SPEED_RELAXED_INNER.get(_inner)
    if fn is None:
        mod, name = _inner.rsplit(".", 1)
        fn = getattr(importlib.import_module(mod), name)
        _SPEED_RELAXED_INNER[_inner] = fn
    return fn(env, **inner_params) * (1.0 - _relax * sprint_gate(env, _cmd, _v0, _v1, _terrains))


def row_fade_scale(env: "ManagerBasedRlEnv", fade: dict[str, float]) -> torch.Tensor:
    """``[B]``: ``1 - fade[column] * row / (rows - 1)``, i.e. 1 on the easiest
    row and ``1 - fade`` on the hardest of each column named in ``fade``; 1 on
    other columns and without a curriculum terrain grid (play / eval)."""
    out = torch.ones(env.num_envs, device=env.device)
    terrain = getattr(env.scene, "terrain", None)
    gen = getattr(getattr(env.cfg.scene, "terrain", None), "terrain_generator", None)
    if not fade or terrain is None or gen is None or not gen.curriculum or gen.num_rows < 2 \
            or getattr(terrain, "terrain_types", None) is None:
        return out
    cols = list(gen.sub_terrains.keys())
    unknown = set(fade) - set(cols)
    if unknown:
        raise ValueError(f"terrain names {sorted(unknown)} not in sub_terrains {cols}")
    per_col = torch.tensor([float(fade.get(c, 0.0)) for c in cols], device=env.device)
    frac = terrain.terrain_levels.float() / float(gen.num_rows - 1)
    return out - per_col[terrain.terrain_types.long()] * frac


def row_faded(
    env: "ManagerBasedRlEnv",
    _inner: str,
    _fade: dict[str, float],
    **inner_params,
) -> torch.Tensor:
    """``inner * row_fade_scale(_fade)``: a reward that fades with the terrain
    row on the named columns. For terms that describe a flat-ground motion
    (the trajectory optimisation's references): they guide the easy rows and
    hand the hard ones over to the task rewards, so the terrain curriculum
    teaches the deviation the terrain needs. ``_inner`` and the pass-through
    params work as in :func:`speed_relaxed`."""
    fn = _SPEED_RELAXED_INNER.get(_inner)
    if fn is None:
        mod, name = _inner.rsplit(".", 1)
        fn = getattr(importlib.import_module(mod), name)
        _SPEED_RELAXED_INNER[_inner] = fn
    return fn(env, **inner_params) * row_fade_scale(env, _fade)


def sprint_stance_knee(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    target: float = -1.1,
    std: float = 0.15,
    v0: float = 4.5,
    v1: float = 5.5,
    terrains: tuple[str, ...] = ("flat",),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Straighter stance knee at sprint: mean over the legs on the ground of
    ``exp(-((q_calf - target) / std)^2)``, under :func:`sprint_gate`. 0 with no
    leg down. ``asset_cfg`` names the 4 calf joints in FL, FR, RL, RR order
    (the contact sensor's wheel order). In [0, 1].

    A straighter knee shortens the knee's lever on the ground force (less calf
    torque per newton of support: ~51 vs 64 N.m per stance leg at 7 m/s with
    15 kg, -1.1 vs -1.44 rad) and lengthens hip-to-axle (0.40 vs 0.355 m), so
    each rad/s of thigh moves the axle ~13 % faster. The calf was the joint at
    its limit at model_35900 (torque p90 1.00, speed p90 0.93 in stance)."""
    contact: ContactSensor = env.scene[sensor_name]
    air = contact.data.current_air_time
    assert air is not None
    down = (air <= 0.0).float()
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    k = torch.exp(-torch.square((q - float(target)) / float(std)))
    pay = (k * down).sum(dim=1) / down.sum(dim=1).clamp_min(1.0)
    return sprint_gate(env, command_name, v0, v1, terrains) * pay


def sprint_swing_fold(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    min_calf: float = -1.5,
    scale: float = 0.2,
    v0: float = 4.5,
    v1: float = 5.5,
    terrains: tuple[str, ...] = ("flat",),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Knee folded past ``min_calf`` in swing at sprint: mean over the 4 legs of
    ``(relu(min_calf - q_calf) / scale)^2`` for legs in the air, under
    :func:`sprint_gate` (flat ground only: a lower swing trips on rough
    ground). Use a negative weight.

    model_35900 folded its calves 0.72 rad per swing in 0.12-0.18 s at up to
    8.4 rad/s of 9.52. On flat ground the wheel only has to clear the floor; a
    shallower fold leaves calf speed for a shorter swing, which a faster
    stride needs."""
    contact: ContactSensor = env.scene[sensor_name]
    air = contact.data.current_air_time
    assert air is not None
    up = (air > 0.0).float()
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    over = torch.clamp(float(min_calf) - q, min=0.0) / max(float(scale), 1e-6)
    return sprint_gate(env, command_name, v0, v1, terrains) * (torch.square(over) * up).mean(dim=1)


# --------------------------------------------------------------------------- #
# Flying-trot targets from the trajectory optimisation                        #
# --------------------------------------------------------------------------- #
def _interp_last(x: torch.Tensor, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear ``ys`` [K, N] at ``x`` [B] along ``xs`` [N] (ascending,
    N >= 2), clamped at the ends: ``[B, K]``."""
    x = torch.clamp(x, float(xs[0]), float(xs[-1]))
    i = torch.searchsorted(xs, x.contiguous(), right=True).clamp(1, xs.numel() - 1)
    x0, x1 = xs[i - 1], xs[i]
    w = ((x - x0) / (x1 - x0)).unsqueeze(1)
    return (ys[:, i - 1] * (1.0 - w.T) + ys[:, i] * w.T).T


def to_gait_target(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v_grid: tuple[float, ...],
    kg_grid: tuple[float, ...],
    grid: tuple[tuple[float, ...], ...],
    payload_event: str = "payload",
) -> torch.Tensor:
    """``[B]``: a gait quantity of the trajectory optimisation
    (``scripts/sprint_feasibility_to.py``), bilinear in the commanded |vx| and
    the env's payload [kg], clamped to the grid. ``grid[k][j]`` is the value
    at ``kg_grid[k]``, ``v_grid[j]`` (both ascending, >= 2 points). Payload
    from :func:`payload_kg` (privileged; 0 without a payload term)."""
    from .domain_randomization import payload_kg

    dev = env.device
    vs = torch.tensor(v_grid, dtype=torch.float32, device=dev)
    ks = torch.tensor(kg_grid, dtype=torch.float32, device=dev)
    g = torch.tensor(grid, dtype=torch.float32, device=dev)  # [K, V]
    if g.shape != (ks.numel(), vs.numel()) or vs.numel() < 2 or ks.numel() < 2:
        raise ValueError(f"grid {tuple(g.shape)} must be (len(kg_grid), len(v_grid)), each >= 2")
    vx = env.command_manager.get_command(command_name)[:, 0].abs().float()
    kg = payload_kg(env, payload_event)
    kg = torch.zeros_like(vx) if kg is None else kg.to(dev).float()
    along_v = _interp_last(vx, vs, g)  # [B, K]
    k = torch.clamp(kg, float(ks[0]), float(ks[-1]))
    i = torch.searchsorted(ks, k.contiguous(), right=True).clamp(1, ks.numel() - 1)
    w = (k - ks[i - 1]) / (ks[i] - ks[i - 1])
    rows = torch.arange(vx.numel(), device=dev)
    return along_v[rows, i - 1] * (1.0 - w) + along_v[rows, i] * w


def _flight_state(env: "ManagerBasedRlEnv", sensor_name: str, contact_force: float = 10.0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(ended [B] bool, duration [B] s)``: a flight (every wheel's force
    history at or below ``contact_force``, as :func:`_stride_state` counts
    contact) ended this step with a touchdown, and how long it lasted (0
    elsewhere). Computed once per step; restarts at every episode start."""
    step = int(env.common_step_counter)
    cache = getattr(env, "_xt_flight_cache", None)
    if cache is not None and cache["step"] == step:
        return cache["out"]
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    assert fh is not None
    up = ~(torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > contact_force).any(dim=1)  # [B]
    run = getattr(env, "_xt_flight_run", None)
    if run is None or run.shape != up.shape:
        run = torch.zeros(up.shape, device=up.device)
    run = torch.where(env.episode_length_buf <= 1, torch.zeros_like(run), run)
    ended = ~up & (run > 0)
    out = (ended, torch.where(ended, run * env.step_dt, torch.zeros_like(run)))
    env._xt_flight_run = torch.where(up, run + 1.0, torch.zeros_like(run))
    env._xt_flight_cache = {"step": step, "out": out}
    return out


def sprint_stride_period_to(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    command_name: str,
    v_grid: tuple[float, ...],
    kg_grid: tuple[float, ...],
    period_grid: tuple[tuple[float, ...], ...],
    ref_period: float,
    min_stroke: float,
    v0: float = 4.5,
    v1: float = 5.5,
    terrains: tuple[str, ...] = ("flat",),
    payload_event: str = "payload",
) -> torch.Tensor:
    """Longer strides, up to the optimised period: at each touchdown (after a
    stance of at least ``min_stroke``), ``clamp((period - ref_period) /
    (T* - ref_period), 0, 1)`` summed over legs, divided by the step time,
    under :func:`sprint_gate`. ``T*`` = :func:`to_gait_target` of
    ``period_grid``.

    Paid per stride, so the pay rate is ``gain x 4 / period``: it rises with
    the period up to ``T*`` (``1 - ref / period`` grows) and falls past it
    (fewer strides at full gain), so ``T*`` is the best period. The
    counterpart of :func:`stride_frequency`, which pays shorter strides."""
    s = _stride_state(env, sensor_name, site_cfg)
    target = to_gait_target(env, command_name, v_grid, kg_grid, period_grid, payload_event)[:, None]
    ok = s["touchdown"] & (s["prev_stroke"] >= min_stroke)
    span = torch.clamp(target - float(ref_period), min=1e-3)
    gain = torch.clamp((s["period"] - float(ref_period)) / span, min=0.0, max=1.0)
    pay = (gain * ok.float()).sum(dim=1) / env.step_dt
    return sprint_gate(env, command_name, v0, v1, terrains) * pay


def sprint_flight_time_to(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v_grid: tuple[float, ...],
    kg_grid: tuple[float, ...],
    flight_grid: tuple[tuple[float, ...], ...],
    v0: float = 4.5,
    v1: float = 5.5,
    terrains: tuple[str, ...] = ("flat",),
    payload_event: str = "payload",
) -> torch.Tensor:
    """Flight phases as long as the optimised gait's: at the touchdown that
    ends a flight (all four wheels up), ``min(duration / T_fl*, 1)``, divided
    by the step time, under :func:`sprint_gate`. ``T_fl*`` =
    :func:`to_gait_target` of ``flight_grid``. Capped at ``T_fl*`` and paid
    per flight, so a flight longer than the target earns no more and comes
    less often."""
    ended, dur = _flight_state(env, sensor_name)
    target = to_gait_target(env, command_name, v_grid, kg_grid, flight_grid, payload_event)
    gain = torch.clamp(dur / torch.clamp(target, min=1e-3), max=1.0) * ended.float()
    return sprint_gate(env, command_name, v0, v1, terrains) * gain / env.step_dt


def sprint_flight_time_long_to(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v_grid: tuple[float, ...],
    kg_grid: tuple[float, ...],
    flight_grid: tuple[tuple[float, ...], ...],
    min_flight: float = 0.03,
    max_ratio: float = 2.0,
    v0: float = 4.5,
    v1: float = 5.5,
    terrains: tuple[str, ...] = ("flat",),
    payload_event: str = "payload",
) -> torch.Tensor:
    """Long flight phases only: at the touchdown that ends a flight (all four
    wheels up), ``clamp((duration - min_flight) / (T_fl* - min_flight), 0, 1)``,
    divided by the step time, under :func:`sprint_gate`; ``T_fl*`` as in
    :func:`sprint_flight_time_to`.

    :func:`sprint_flight_time_to` pays ``duration / T_fl*``, the same per
    second of flight however it is split, so many one-step hops earn as much
    as a few long flights. Here a flight of ``min_flight`` or less earns
    nothing and the pay per second of flight grows with the duration up to
    ``T_fl*``, so only lengthening the flight pays. A flight longer than
    ``max_ratio x T_fl*`` earns nothing: the gait cannot fly that long, so it
    is a contact the sensor missed, not a flight."""
    ended, dur = _flight_state(env, sensor_name)
    target = to_gait_target(env, command_name, v_grid, kg_grid, flight_grid, payload_event)
    span = torch.clamp(target - float(min_flight), min=1e-3)
    gain = torch.clamp((dur - float(min_flight)) / span, min=0.0, max=1.0)
    gain = gain * (ended & (dur <= float(max_ratio) * target)).float()
    return sprint_gate(env, command_name, v0, v1, terrains) * gain / env.step_dt


def _to_table(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v_grid: tuple[float, ...],
    kg_grid: tuple[float, ...],
    table: tuple,
    payload_event: str = "payload",
) -> torch.Tensor:
    """``[B, ...]``: :func:`to_gait_target` for a table of values per grid
    point (``table[k][i]`` any shape at ``kg_grid[k]``, ``v_grid[i]``), bilinear
    in the commanded |vx| and the payload, clamped to the grid."""
    from .domain_randomization import payload_kg

    dev = env.device
    t = torch.tensor(table, dtype=torch.float32, device=dev)  # [K, V, ...]
    vs = torch.tensor(v_grid, dtype=torch.float32, device=dev)
    ks = torch.tensor(kg_grid, dtype=torch.float32, device=dev)
    if tuple(t.shape[:2]) != (ks.numel(), vs.numel()) or vs.numel() < 2 or ks.numel() < 2:
        raise ValueError(f"table {tuple(t.shape)} must start with (len(kg_grid), len(v_grid)), each >= 2")
    vx = env.command_manager.get_command(command_name)[:, 0].abs().float()
    kg = payload_kg(env, payload_event)
    kg = torch.zeros_like(vx) if kg is None else kg.to(dev).float()

    def bracket(x, g):
        x = torch.clamp(x, float(g[0]), float(g[-1]))
        i = torch.searchsorted(g, x.contiguous(), right=True).clamp(1, g.numel() - 1)
        return i - 1, i, (x - g[i - 1]) / (g[i] - g[i - 1])

    k0, k1, wk = bracket(kg, ks)
    i0, i1, wv = bracket(vx, vs)
    tail = (1,) * (t.dim() - 2)
    wk, wv = wk.view(-1, *tail), wv.view(-1, *tail)
    lo = t[k0, i0] * (1.0 - wv) + t[k0, i1] * wv
    hi = t[k1, i0] * (1.0 - wv) + t[k1, i1] * wv
    return lo * (1.0 - wk) + hi * wk


def sprint_joint_ref_to(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    v_grid: tuple[float, ...],
    kg_grid: tuple[float, ...],
    joint_ref: tuple,
    period_grid: tuple[tuple[float, ...], ...],
    std: float,
    v0: float = 4.5,
    v1: float = 5.5,
    terrains: tuple[str, ...] = ("flat",),
    payload_event: str = "payload",
) -> torch.Tensor:
    """Each leg's thigh and calf on the optimised gait's trajectory, timed from
    that leg's own last touchdown: ``mean over legs of exp(-(dq_thigh^2 +
    dq_calf^2) / std^2)``, under :func:`sprint_gate`.

    ``joint_ref[k][i]`` is ``[4, P]`` (front thigh, front calf, rear thigh,
    rear calf) over one cycle from touchdown at phases ``p / P``
    (``config/dhav1w/to_joint_reference.py``); the cycle is
    :func:`to_gait_target` of ``period_grid``. A leg's phase is the time since
    its last touchdown (:func:`_stride_state`, ``site_cfg`` sites in
    ``asset_cfg`` leg order FL, FR, RL, RR) over that period, held at the end
    of the cycle once it runs past it (the reference is then the pose just
    before the next touchdown). Legs that have not touched down yet this
    episode earn nothing.

    ``asset_cfg`` names the 8 joints as (thigh, calf) per leg in that order.
    Unlike the period and flight terms, which pay only at the end of a stride
    that already has the right timing, this pays at every step for how close
    the legs are to the gait, so a partial move toward it already earns."""
    _stride_state(env, sensor_name, site_cfg)
    st = env._xt_stride
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids].view(-1, 4, 2)  # [B, leg, (thigh, calf)]
    now = (env.episode_length_buf.float() * env.step_dt)[:, None]
    tau = now - st["td_t"]  # [B, 4], nan before the first touchdown
    period = to_gait_target(env, command_name, v_grid, kg_grid, period_grid, payload_event)[:, None]
    ref = _to_table(env, command_name, v_grid, kg_grid, joint_ref, payload_event)  # [B, 4, P]
    P = ref.shape[-1]
    pos = torch.clamp(torch.nan_to_num(tau, nan=0.0) / torch.clamp(period, min=1e-3), 0.0, 1.0) * P  # [B, 4]
    pos = torch.clamp(pos, max=P - 1.0)  # past the cycle: hold the last sample (just before touchdown)
    j0 = pos.floor().long()
    j1 = torch.clamp(j0 + 1, max=P - 1)
    w = pos - j0.float()
    row = torch.tensor([0, 0, 2, 2], device=q.device)  # front legs use joints 0-1, rear 2-3
    out = []
    for j in range(2):
        r = ref[:, row + j, :]  # [B, 4 legs, P]
        a = torch.gather(r, 2, j0[..., None])[..., 0]
        b = torch.gather(r, 2, j1[..., None])[..., 0]
        out.append(a * (1.0 - w) + b * w)
    err = (q[..., 0] - out[0]).square() + (q[..., 1] - out[1]).square()
    valid = torch.isfinite(tau).float()
    k = torch.exp(-err / float(std) ** 2) * valid
    return sprint_gate(env, command_name, v0, v1, terrains) * k.sum(dim=1) / 4.0


def sprint_trunk_ref_to(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    command_name: str,
    v_grid: tuple[float, ...],
    kg_grid: tuple[float, ...],
    base_ref: tuple,
    period_grid: tuple[tuple[float, ...], ...],
    std_pitch: float,
    std_height: float,
    v0: float = 4.5,
    v1: float = 5.5,
    terrains: tuple[str, ...] = ("flat",),
    payload_event: str = "payload",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Trunk height and pitch on the optimised gait's trajectory (DeepMimic's
    root terms): ``exp(-(dpitch / std_pitch)^2 - (dz / std_height)^2)``, under
    :func:`sprint_gate`.

    ``base_ref[k][i]`` is ``[C, P]`` with rows (height above ground [m], pitch
    [rad, + nose down], ...) over one cycle from the FL touchdown
    (``config/dhav1w/to_rsi_reference.py`` ``BASE``). The trunk repeats every
    half cycle (one diagonal pair's stance each), so its phase is the time
    since the latest touchdown of any leg (:func:`_stride_state`) over the
    period, held at the half cycle once it runs past it. Height is the root
    above the env origin, so use it on flat columns only. Nothing is paid
    before the first touchdown of the episode (or the reference start's
    seeded one)."""
    _stride_state(env, sensor_name, site_cfg)
    st = env._xt_stride
    asset: Entity = env.scene[asset_cfg.name]
    now = (env.episode_length_buf.float() * env.step_dt)[:, None]
    tau = torch.nan_to_num(now - st["td_t"], nan=float("inf")).min(dim=1)[0]  # [B]
    valid = torch.isfinite(tau)
    period = to_gait_target(env, command_name, v_grid, kg_grid, period_grid, payload_event)
    ref = _to_table(env, command_name, v_grid, kg_grid, base_ref, payload_event)  # [B, C, P]
    P = ref.shape[-1]
    pos = torch.clamp(torch.where(valid, tau, 0.0) / torch.clamp(period, min=1e-3), 0.0, 0.5) * P
    pos = torch.clamp(pos, max=P - 1.0)
    j0 = pos.floor().long()
    j1 = torch.clamp(j0 + 1, max=P - 1)
    w = pos - j0.float()

    def at(c: int) -> torch.Tensor:
        a = torch.gather(ref[:, c, :], 1, j0[:, None])[:, 0]
        b = torch.gather(ref[:, c, :], 1, j1[:, None])[:, 0]
        return a * (1.0 - w) + b * w

    g = asset.data.projected_gravity_b
    pitch = torch.atan2(g[:, 0], -g[:, 2])
    height = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    err = ((pitch - at(1)) / float(std_pitch)).square() + ((height - at(0)) / float(std_height)).square()
    k = torch.exp(-err) * valid.float()
    return sprint_gate(env, command_name, v0, v1, terrains) * k


def sprint_joint_level(
    env: "ManagerBasedRlEnv",
    command_name: str,
    target: float,
    std: float,
    asset_cfg: SceneEntityCfg,
    v0: float = 4.5,
    v1: float = 5.5,
    terrains: tuple[str, ...] = ("flat",),
) -> torch.Tensor:
    """Joints held at a fixed angle at speed: ``mean over asset_cfg's joints of
    exp(-((q - target) / std)^2)``, under :func:`sprint_gate`. In [0, 1].

    For joints the optimised gait keeps still, e.g. the hips (the trajectory
    optimisation is planar: hips at 0)."""
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    k = torch.exp(-((q - float(target)) / float(std)).square()).mean(dim=1)
    return sprint_gate(env, command_name, v0, v1, terrains) * k


def sprint_pitch_to(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v_grid: tuple[float, ...],
    kg_grid: tuple[float, ...],
    pitch_grid: tuple[tuple[float, ...], ...],
    band: float,
    v0: float = 3.2,
    v1: float = 4.2,
    terrains: tuple[str, ...] = ("flat",),
    payload_event: str = "payload",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Trunk pitch near the optimised gait's at speed: ``relu(|pitch - P*| -
    band)^2`` [rad^2], under :func:`sprint_gate`. ``pitch`` is the nose-down
    pitch from the projected gravity (MuJoCo sign: + nose down), ``P*`` =
    :func:`to_gait_target` of ``pitch_grid`` [rad] (the grid's mean pitch over a
    stride). Use as a penalty (negative weight)."""
    asset: Entity = env.scene[asset_cfg.name]
    g = asset.data.projected_gravity_b
    pitch = torch.atan2(g[:, 0], -g[:, 2])
    target = to_gait_target(env, command_name, v_grid, kg_grid, pitch_grid, payload_event)
    excess = torch.clamp((pitch - target).abs() - float(band), min=0.0)
    return sprint_gate(env, command_name, v0, v1, terrains) * excess.square()


def sprint_stance_knee_to(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v_grid: tuple[float, ...],
    kg_grid: tuple[float, ...],
    front_grid: tuple[tuple[float, ...], ...],
    rear_grid: tuple[tuple[float, ...], ...],
    std: float = 0.4,
    v0: float = 4.5,
    v1: float = 5.5,
    terrains: tuple[str, ...] = ("flat",),
    payload_event: str = "payload",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """:func:`sprint_stance_knee` with the optimised stance calf angle as the
    target: front legs toward :func:`to_gait_target` of ``front_grid``, rear
    legs toward ``rear_grid`` (``asset_cfg``: the 4 calf joints in FL, FR, RL,
    RR order). In [0, 1]."""
    contact: ContactSensor = env.scene[sensor_name]
    air = contact.data.current_air_time
    assert air is not None
    down = (air <= 0.0).float()
    f = to_gait_target(env, command_name, v_grid, kg_grid, front_grid, payload_event)
    r = to_gait_target(env, command_name, v_grid, kg_grid, rear_grid, payload_event)
    target = torch.stack((f, f, r, r), dim=1)
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    k = torch.exp(-torch.square((q - target) / float(std)))
    pay = (k * down).sum(dim=1) / down.sum(dim=1).clamp_min(1.0)
    return sprint_gate(env, command_name, v0, v1, terrains) * pay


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


# --------------------------------------------------------------------------- #
# Left-right leg clearance                                                    #
# --------------------------------------------------------------------------- #
def leg_pair_clearance(
    env: "ManagerBasedRlEnv",
    site_cfg: SceneEntityCfg,
    pairs: tuple[tuple[int, int], ...],
    min_gap: float,
    scale: float = 0.05,
) -> torch.Tensor:
    """Lateral axle-to-axle distance of left/right leg pairs in the base frame
    (``pairs`` index ``site_cfg``'s sites, left first): ``sum ((min_gap - gap)
    / scale)^2`` over pairs closer than ``min_gap`` [m]. A margin before the
    legs touch, since MuJoCo CPU (the evaluator) collides more often than the
    training sim. Use a negative weight."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[site_cfg.name]
    p = asset.data.site_pos_w[:, site_cfg.site_ids, :] - asset.data.root_link_pos_w.unsqueeze(1)
    B, W, _ = p.shape
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(B, W, 4)
    y = quat_apply_inverse(quat.reshape(-1, 4), p.reshape(-1, 3)).view(B, W, 3)[..., 1]
    total = torch.zeros(B, device=y.device)
    for left, right in pairs:
        gap = y[:, left] - y[:, right]
        total += torch.square(torch.clamp(min_gap - gap, min=0.0) / scale)
    return total


def leg_pair_clearance_xz(
    env: "ManagerBasedRlEnv",
    site_cfg: SceneEntityCfg,
    pairs: tuple[tuple[int, int], ...],
    min_gap: float,
    scale: float = 0.05,
) -> torch.Tensor:
    """Fore-aft counterpart of :func:`leg_pair_clearance`: the axle-to-axle
    distance of same-side front/rear pairs in the base x-z plane (``pairs``
    index ``site_cfg``'s sites), ``sum ((min_gap - gap) / scale)^2`` over pairs
    closer than ``min_gap`` [m]. The front and rear wheel of a side turn in the
    same plane, so they hit when their axles come within a wheel diameter
    (2 x 0.086 m), whatever the lateral gap. Use a negative weight."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[site_cfg.name]
    p = asset.data.site_pos_w[:, site_cfg.site_ids, :] - asset.data.root_link_pos_w.unsqueeze(1)
    B, W, _ = p.shape
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(B, W, 4)
    pb = quat_apply_inverse(quat.reshape(-1, 4), p.reshape(-1, 3)).view(B, W, 3)
    total = torch.zeros(B, device=pb.device)
    for a, b in pairs:
        d = pb[:, a, :] - pb[:, b, :]
        gap = torch.sqrt(d[:, 0] ** 2 + d[:, 2] ** 2)
        total += torch.square(torch.clamp(min_gap - gap, min=0.0) / scale)
    return total


def cylinder_pair_clearance(
    pa: torch.Tensor, pb: torch.Tensor, axis_a: torch.Tensor, axis_b: torch.Tensor, radius: float, half_len: float,
) -> torch.Tensor:
    """Signed gap [m] between two equal cylinders (centres ``pa``, ``pb`` [B, 3], unit axes [B, 3]) about their
    mean axis ``n``. The Minkowski difference of two parallel cylinders is a cylinder of radius ``2 radius`` and
    half-length ``2 half_len``, so with ``ax = |d.n| - 2 a`` and ``rad = |d - (d.n) n| - 2 r``: outside,
    ``sqrt(relu(ax)^2 + relu(rad)^2)``; overlapping, ``max(ax, rad)`` (negative, the shallower penetration).
    Each axis is tilted by ``phi`` from ``n`` when the hips abduct differently, so each cylinder's reach along ``n``
    is ``a = half_len cos(phi) + radius sin(phi)`` and across it ``r = radius cos(phi) + half_len sin(phi)``
    (``cos(phi) = |axis_a + axis_b| / 2``, ``sin(phi) = |axis_a - axis_b| / 2``). Exact for parallel axes,
    conservative otherwise: against ``mujoco.mj_geomDistance`` on dhav1w.xml (FL-RL wheels, random leg poses with
    the hips over their full range) it missed no touch and read 0.8 cm low on average."""
    s = axis_a + axis_b
    cos_phi = 0.5 * s.norm(dim=-1)
    sin_phi = 0.5 * (axis_a - axis_b).norm(dim=-1)
    n = s / s.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    d = pb - pa
    along = (d * n).sum(-1)
    ax = along.abs() - 2.0 * (half_len * cos_phi + radius * sin_phi)
    rad = (d - along.unsqueeze(-1) * n).norm(dim=-1) - 2.0 * (radius * cos_phi + half_len * sin_phi)
    outside = torch.sqrt(torch.relu(ax) ** 2 + torch.relu(rad) ** 2)
    return torch.where((ax > 0) | (rad > 0), outside, torch.maximum(ax, rad))


def wheel_pair_clearance(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    pairs: tuple[tuple[int, int], ...],
    radius: float,
    half_len: float,
    safe_gap: float,
    min_gap: float = -0.02,
) -> torch.Tensor:
    """Barrier on the geometric gap between the wheel cylinders of ``pairs`` (indices into ``asset_cfg``'s
    wheel bodies, in order): ``sum (relu(safe_gap - c) / safe_gap)^2``, with ``c`` the gap of
    :func:`cylinder_pair_clearance` clamped below at ``min_gap``. 0 beyond ``safe_gap``, 1 at touch. The wheel
    axis is the wheel body's y axis, which wheel spin leaves unchanged and hip abduction tilts. Unlike
    :func:`leg_pair_clearance_xz` it sees the lateral offset of the two wheels, so a pair stepping past each other
    with the wheels side by side is not charged. Use a negative weight."""
    from mjlab.utils.lab_api.math import quat_apply  # noqa: PLC0415

    asset: Entity = env.scene[asset_cfg.name]
    pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
    quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids]
    B, W, _ = pos.shape
    y = torch.tensor((0.0, 1.0, 0.0), device=pos.device).expand(B * W, 3)
    axes = quat_apply(quat.reshape(-1, 4), y).view(B, W, 3)
    total = torch.zeros(B, device=pos.device)
    for a, b in pairs:
        c = cylinder_pair_clearance(pos[:, a], pos[:, b], axes[:, a], axes[:, b], radius, half_len).clamp_min(min_gap)
        total += torch.square(torch.relu(safe_gap - c) / safe_gap)
    return total


# --------------------------------------------------------------------------- #
# Roll attitude and pitch while accelerating                                  #
# --------------------------------------------------------------------------- #
def roll_sin2(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    """``g_y^2`` of the projected gravity = ``sin^2(roll) cos^2(pitch)``: roll
    alone, at every speed and terrain. ``flat_orientation`` charges roll and
    pitch together and, at -2.5, only 0.15 /s for a 14 deg lean; model_39300 held
    -13 to -24 deg of roll for seconds under a sideways payload (sweep group H)
    before falling. Use a negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.square(asset.data.projected_gravity_b[:, 1])


def accel_pitch(
    env: "ManagerBasedRlEnv",
    command_name: str,
    lag_v0: float = 0.5,
    lag_v1: float = 1.5,
    band_rad: float = 0.0873,
    max_time_s: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``gate * max(0, |pitch| - band_rad)^2`` while the robot is still catching up
    with its forward command: ``gate`` rises 0 -> 1 as ``cmd_vx - vx`` goes
    ``lag_v0`` -> ``lag_v1`` [m/s]. Pitch beyond the band [rad] while accelerating
    is charged; cruise pitch (gate 0) is left to the sprint terms. model_39300
    pitched +11-12 deg at ~2 s into every sweep run (0 -> 6.3 m/s step).

    ``max_time_s`` (None = off) charges only the first ``max_time_s`` seconds
    after the command was drawn (the twist term's ``time_since_resample``). At a
    command above what the robot can hold it lags for the whole command, and the
    term then charged its cruise pitch: model_36899 at 6.5 m/s paid -1.0 /s and
    ran slower than at 6.0. Use a negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    lag = cmd[:, 0] - asset.data.root_link_lin_vel_b[:, 0]
    gate = torch.clamp((lag - lag_v0) / (lag_v1 - lag_v0), 0.0, 1.0)
    if max_time_s is not None:
        t = env.command_manager.get_term(command_name).time_since_resample
        gate = gate * (t < float(max_time_s)).float()
    pitch = torch.asin(torch.clamp(asset.data.projected_gravity_b[:, 0], -1.0, 1.0))
    return gate * torch.square(torch.clamp(pitch.abs() - band_rad, min=0.0))


def touchdown_rim_match(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    wheel_body_cfg: SceneEntityCfg,
    wheel_radius: float = 0.086,
    max_slip: float = 5.0,
) -> torch.Tensor:
    """Braking slip of the wheels that touch down this step, ``sum over them of
    relu(v_patch_fwd)^2`` [m^2/s^2]. Use a negative weight.

    ``v_patch = v_axle + omega_wheel x (-R z)`` is the world velocity of the rim
    point at the bottom of the wheel, with ``omega_wheel`` the wheel body's
    absolute angular velocity (wheel joint plus the leg's rotation), and
    ``v_patch_fwd`` its component along the heading. Positive: the rim meets
    the ground moving forward, so friction brakes the robot. Above 3.87 m/s
    (45 rad/s x R) the wheel cannot spin fast enough on its own, and the leg
    has to sweep the hub back at touchdown. One-sided (a rim landing backward,
    a push, is free) and charged at the first-contact step only, so stance
    propulsion by leg sweep stays free: charging the stance-long ``v - wR``
    slip cost a teammate's run ~0.5 m/s of top speed. Site and body orders
    must match the sensor's (FL, FR, RL, RR)."""
    asset: Entity = env.scene[site_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt)  # [B, W]
    v_axle = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :]  # [B, W, 3]
    omega = asset.data.body_link_ang_vel_w[:, wheel_body_cfg.body_ids, :]  # [B, W, 3]
    down = torch.zeros_like(v_axle)
    down[..., 2] = -float(wheel_radius)
    v_patch = v_axle + torch.cross(omega, down, dim=-1)
    yaw = asset.data.heading_w  # [B]
    fwd = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)  # [B, 2]
    v_fwd = (v_patch[..., :2] * fwd[:, None, :]).sum(-1)  # [B, W]
    brake = torch.clamp(v_fwd, min=0.0, max=float(max_slip))
    return (first.float() * brake.square()).sum(dim=1)


# --------------------------------------------------------------------------- #
# Wheel drive headroom (judges: no wheel demand at the motor's top speed)
# --------------------------------------------------------------------------- #
_WHEEL_JOINTS_CFG = SceneEntityCfg("robot", joint_names=(".*_wheel_joint",))
_WHEEL_ACTION_TERMS = ("Vel_FL", "Vel_FR", "Vel_RL", "Vel_RR")


def wheel_command_excess(
    env: "ManagerBasedRlEnv",
    target_limit: float,
    action_scale: float,
    norm: float = 4.5,
    max_excess: float = 30.0,
    action_term_names: tuple[str, ...] = _WHEEL_ACTION_TERMS,
) -> torch.Tensor:
    """Wheel velocity target asked beyond ``target_limit`` [rad/s], from the RAW action:
    ``mean over wheels of min(relu(|a| action_scale - target_limit) / norm, max_excess)``. Use a negative weight.

    The deploy clip (45 rad/s, ``WHEEL_NO_LOAD_SPEED``) is not touched: the term is on what the policy asks.
    It reads the raw action, before the clip, because beyond the clip every action is the same target: a
    term on the executed target is flat there and gives PPO no direction (the Settle line's wheel action
    sits at p50 13, a 65 rad/s target, clipped on 98 % of steps; REPORT_stage_analysis.md 12.2). Linear,
    so the pull is the same at any distance; ``max_excess`` bounds it for the value function."""
    am = env.action_manager
    cols = _action_term_cols(env, tuple(action_term_names))
    target = am.action[:, cols].abs() * float(action_scale)
    return torch.clamp((target - float(target_limit)) / float(norm), min=0.0, max=float(max_excess)).mean(dim=1)


def wheel_speed_excess(
    env: "ManagerBasedRlEnv",
    speed_limit: float,
    norm: float = 4.0,
    asset_cfg: SceneEntityCfg = _WHEEL_JOINTS_CFG,
) -> torch.Tensor:
    """Wheel speed beyond ``speed_limit`` [rad/s]: ``mean over wheels of (relu(|w| - speed_limit) / norm)^2``.
    Use a negative weight.

    Under ``wheel_over_no_load`` (charges only past 45 rad/s, the back-driven range): 27-44 of 93 sweep runs
    per checkpoint still peak above 45 rad/s, mostly at touchdowns and on obstacles (section 10)."""
    asset: Entity = env.scene[asset_cfg.name]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids].abs()
    return torch.square(torch.relu(w - float(speed_limit)) / float(norm)).mean(dim=1)


def wheel_torque_at_speed(
    env: "ManagerBasedRlEnv",
    soft_limit: float = 0.85,
    speed_lo: float = 30.0,
    speed_hi: float = 38.0,
    asset_cfg: SceneEntityCfg = _WHEEL_JOINTS_CFG,
) -> torch.Tensor:
    """Wheel torque near the motor's limit while the wheel runs near its top speed: ``mean over wheels of
    gate(|w|) * (relu(use - soft_limit) / (1 - soft_limit))^2``, with ``use`` the DcMotor torque use
    (:func:`dc_torque_use`: ``|tau| / 14 (1 - w / 45)``) and ``gate`` 0 below ``speed_lo``, 1 above
    ``speed_hi`` rad/s. Use a negative weight.

    This is the derating case the judges named: torque demanded on the motor's curve at top speed. On the
    flat dash the wheels are torque-saturated 98.7 % of the time at ~38 rad/s (12.2). A target at 40.5 rad/s
    with the wheel at 38 asks 0.5 x 2.5 = 1.25 N.m of the 2.2 available (use 0.57), so a policy that keeps
    its target under :func:`wheel_command_excess`'s limit pays nothing here."""
    asset: Entity = env.scene[asset_cfg.name]
    use = dc_torque_use(env, asset, asset_cfg.joint_ids)
    w = asset.data.joint_vel[:, asset_cfg.joint_ids].abs()
    gate = torch.clamp((w - float(speed_lo)) / max(float(speed_hi) - float(speed_lo), 1e-6), 0.0, 1.0)
    over = torch.relu(use - float(soft_limit)) / max(1.0 - float(soft_limit), 1e-6)
    return (gate * torch.square(over)).mean(dim=1)


# --------------------------------------------------------------------------- #
# One-sided forward tracking: overshoot at low/mid commands, shortfall at high
# --------------------------------------------------------------------------- #
def track_lin_vel_x_overshoot(
    env: "ManagerBasedRlEnv",
    command_name: str,
    dead_zone: float = 0.05,
    min_cmd: float = 0.2,
    v_full: float = 4.0,
    v_off: float = 5.0,
    settle_s: float = 1.0,
    max_err: float = 2.0,
) -> torch.Tensor:
    """Forward speed ABOVE the command [m/s]: ``relu((v_x - cmd_x) sign(cmd_x) - dead_zone)``, clamped at
    ``max_err``, on envs commanded at least ``min_cmd``, fading from 1 at ``|cmd_x|`` = ``v_full`` to 0 at
    ``v_off``, once ``settle_s`` has passed since the last twist resample (braking from a faster segment is
    the transient term's). Use a negative weight.

    The symmetric kernels charge an overshoot little (``track_lin_vel_x`` std 0.4 |cmd|), and two terms pay
    for it: ``directional_progress`` up to 1.05 x the command and ``stance_retraction`` for any leg sweep. The
    local speed ladder of model_4400 held 4.30 / 4.78 m/s on 4.2 / 4.6 commands (12.4), and at 3.0 the wheels
    rolled at full speed (rim 3.29 m/s) with the legs braking."""
    asset: Entity = env.scene["robot"]
    term = env.command_manager.get_term(command_name)
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    e = (asset.data.root_link_lin_vel_b[:, 0] - cmd_x) * torch.sign(cmd_x)
    over = torch.clamp(e - float(dead_zone), min=0.0, max=float(max_err))
    mag = cmd_x.abs()
    fade = torch.clamp((float(v_off) - mag) / max(float(v_off) - float(v_full), 1e-6), 0.0, 1.0)
    active = mag >= float(min_cmd)
    since = getattr(term, "time_since_resample", None)
    if since is not None:
        active = active & (since >= float(settle_s))
    return over * fade * active.float()


def track_lin_vel_x_shortfall(
    env: "ManagerBasedRlEnv",
    command_name: str,
    dead_zone: float = 0.1,
    v0: float = 3.5,
    v1: float = 5.0,
    settle_s: float = 3.0,
    max_err: float = 3.0,
    exclude_sprint: bool = True,
) -> torch.Tensor:
    """Forward speed BELOW a high command [m/s]: ``relu((cmd_x - v_x) sign(cmd_x) - dead_zone)``, clamped at
    ``max_err``, times :func:`speed_gate` (``v0 -> v1``), once ``settle_s`` has passed since the last resample
    (0 -> 5 m/s takes 2.8-3.6 s, 9.1). Sprint-lane envs (commands above the cap) are exempt with
    ``exclude_sprint``. Use a negative weight.

    At 5-6 m/s the exp kernel's std is 2.0-2.4 m/s, so a 0.6 m/s shortfall keeps 94 % of
    ``track_lin_vel_x``; the at-cap absolute error of the stage runs sat at 0.66-0.88 m/s (section 11), and
    the sweep holds 5.0-5.5 m/s on a 6.0 command."""
    asset: Entity = env.scene["robot"]
    term = env.command_manager.get_term(command_name)
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    e = (cmd_x - asset.data.root_link_lin_vel_b[:, 0]) * torch.sign(cmd_x)
    short = torch.clamp(e - float(dead_zone), min=0.0, max=float(max_err))
    gate = speed_gate(env, command_name, v0, v1)
    since = getattr(term, "time_since_resample", None)
    if since is not None:
        gate = gate * (since >= float(settle_s)).float()
    if exclude_sprint:
        sprint = getattr(term, "is_sprint_env", None)
        if sprint is not None:
            gate = gate * (~sprint).float()
    return short * gate


# --------------------------------------------------------------------------- #
# Thigh-driven stride: reach at front touchdown, no braking work in swing,
# and the wheel-to-lower-calf clearance the longer stroke needs
# --------------------------------------------------------------------------- #
def touchdown_reach(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    site_cfg: SceneEntityCfg,
    wheel_ids: tuple[int, ...] = (0, 1),
    x_lo: float = 0.0,
    x_hi: float = 0.12,
    v0: float = 4.0,
    v1: float = 5.0,
) -> torch.Tensor:
    """Per touchdown of the wheels ``wheel_ids`` (contact columns FL FR RL RR = 0 1 2 3): how far the axle lands
    AHEAD of its hip (thigh link) along the heading, as ``clamp((x_td - x_lo) / (x_hi - x_lo), 0, 1)``; summed over
    the legs touching down this step, times :func:`speed_gate` (``v0 -> v1``). In [0, len(wheel_ids)]; positive weight.

    The first contact is seen up to one policy step after the real touchdown, while the stance has already swept
    the axle back at ``v_base - v_axle``; the reading is moved back to the touchdown instant with
    ``x + (v_base - v_axle) * contact_time`` (as rith-run's ``touchdown_ahead_of_hip``).

    Why: the 7.8 m/s policy of the comparison lands its front wheels 23 cm ahead of the hip with a 28 % longer
    stride at a lower cadence, driven by the thigh; A6 (phase2_split_vpies_progress.md 4.4) moved its front landing
    from -3 to +6 cm and held 5.72 m/s instead of 5.34. The reverse was also seen: rith-run's S3 landed 7.5 cm ahead
    and the front wheel's load pitched it nose-up, so ``x_hi`` caps the pay: a landing beyond it earns nothing more.
    ``asset_cfg.body_ids`` (thigh links) and ``site_cfg.site_ids`` (axle sites) are the legs of ``wheel_ids``, in
    the same order."""
    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    ids = list(wheel_ids)
    yaw = asset.data.heading_w
    f = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)  # [B, 2]
    hip = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :2]
    axle = asset.data.site_pos_w[:, site_cfg.site_ids, :2]
    x = torch.sum((axle - hip) * f.unsqueeze(1), dim=-1)  # [B, n]
    v_base = torch.sum(asset.data.root_link_lin_vel_w[:, :2] * f, dim=-1)
    v_axle = torch.sum(asset.data.site_lin_vel_w[:, site_cfg.site_ids, :2] * f.unsqueeze(1), dim=-1)
    t_c = contact.data.current_contact_time
    assert t_c is not None
    x_td = x + (v_base.unsqueeze(1) - v_axle) * t_c[:, ids]
    reach = torch.clamp((x_td - float(x_lo)) / max(float(x_hi) - float(x_lo), 1e-6), 0.0, 1.0)
    first = contact.compute_first_contact(env.step_dt)[:, ids].float()
    return torch.sum(reach * first, dim=1) * speed_gate(env, command_name, v0, v1)


def swing_negative_work(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    contact_force: float = 1.0,
) -> torch.Tensor:
    """Braking power [W] of the thigh and calf joints of every leg whose wheel is off the ground:
    ``sum of relu(-tau * qdot)``. Stance is free. Use a negative weight (A6: -0.002 per W).

    A4 / A6 (phase2_split_vpies_progress.md 4.4): in swing the knee pushed +49-58 W while the thigh braked
    -46-52 W on the front legs; the comparison's 7.8 m/s policy does 2.4x our positive thigh work while ours
    mostly brakes (+7 / -18 J/m). Work the thigh spends braking its own swing is work it does not put into the
    stance stroke. ``asset_cfg.joint_ids``: thigh and calf of FL, FR, RL, RR, in that order (two per leg)."""
    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    fh = contact.data.force_history
    assert fh is not None
    air = torch.max(torch.norm(fh, dim=-1), dim=-1)[0] <= float(contact_force)  # [B, 4]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids]
    brake = torch.relu(-tau * w)  # [B, 8]
    return (brake * air.repeat_interleave(2, dim=1).float()).sum(dim=1)


def _point_cylinder_gap(p, c, n, radius, half_len):
    """Signed distance [..] from points ``p`` to cylinders (centre ``c``, unit axis ``n``)."""
    d = p - c
    along = (d * n).sum(-1)
    radial = (d - along.unsqueeze(-1) * n).norm(dim=-1)
    ax = along.abs() - half_len
    rad = radial - radius
    outside = torch.sqrt(torch.relu(ax) ** 2 + torch.relu(rad) ** 2)
    return torch.where((ax > 0) | (rad > 0), outside, torch.maximum(ax, rad))


def wheel_calf_clearance(
    env: "ManagerBasedRlEnv",
    pairs: tuple[tuple[str, str], ...],
    wheel_radius: float,
    wheel_half_len: float,
    safe_gap: float,
    min_gap: float = -0.02,
    samples: int = 7,
    asset_name: str = "robot",
) -> torch.Tensor:
    """Barrier on the gap between a wheel collision cylinder and another leg's lower calf collision cylinder:
    ``sum over pairs of (relu(safe_gap - gap) / safe_gap)^2``, gap clamped at ``min_gap``. Use a negative weight.

    ``pairs``: (wheel body, calf geom) names, e.g. ``("FL_wheel", "RL_calf_collision3")``. The calf cylinder's
    pose, radius and half-length are read from the compiled model once; its axis is sampled at ``samples`` points
    and the gap is the smallest point-to-wheel-cylinder distance minus the calf radius. The wheel's axis is its
    body's y axis (as :func:`wheel_pair_clearance`). FL-RL_calf3 / FR-RR_calf3 is the next most frequent
    self-contact after the wheel pairs (REPORT_stage_analysis.md 6.6: 4 of clear's 45 colliding runs), and a
    longer stroke sweeps the front wheel further back past the rear calf."""
    from mjlab.utils.lab_api.math import quat_apply  # noqa: PLC0415

    asset: Entity = env.scene[asset_name]
    key = (pairs, samples)
    cache = env.__dict__.setdefault("_xt_wcc", {})
    if key not in cache:
        m = env.sim.mj_model
        names = asset.body_names
        geo = []
        for wheel, calf in pairs:
            g = m.geom(f"{asset_name}/{calf}")
            body = m.body(int(g.bodyid[0])).name.split("/")[-1]
            geo.append((names.index(wheel), names.index(body), torch.tensor(g.pos, dtype=torch.float32),
                        torch.tensor(g.quat, dtype=torch.float32), float(g.size[0]), float(g.size[1])))
        w_ids = torch.tensor([x[0] for x in geo], device=env.device)
        c_ids = torch.tensor([x[1] for x in geo], device=env.device)
        g_pos = torch.stack([x[2] for x in geo]).to(env.device)
        g_quat = torch.stack([x[3] for x in geo]).to(env.device)
        rad = torch.tensor([x[4] for x in geo], device=env.device)
        half = torch.tensor([x[5] for x in geo], device=env.device)
        cache[key] = (w_ids, c_ids, g_pos, g_quat, rad, half)
    w_ids, c_ids, g_pos, g_quat, rad, half = cache[key]
    B, P = asset.data.body_link_pos_w.shape[0], w_ids.numel()

    def apply(q, v):
        return quat_apply(q.reshape(-1, 4), v.reshape(-1, 3)).view(B, P, 3)

    bq = asset.data.body_link_quat_w[:, c_ids]  # calf body
    bp = asset.data.body_link_pos_w[:, c_ids]
    gp = bp + apply(bq, g_pos.expand(B, P, 3))
    # geom axis (local z of the geom frame) in the world: body quat * geom quat * z
    z = torch.zeros(B, P, 3, device=env.device)
    z[..., 2] = 1.0
    gz = apply(bq, apply(g_quat.expand(B, P, 4), z))
    t = torch.linspace(-1.0, 1.0, int(samples), device=env.device)  # [S]
    pts = gp.unsqueeze(2) + (t.view(1, 1, -1, 1) * half.view(1, P, 1, 1)) * gz.unsqueeze(2)  # [B, P, S, 3]
    wp = asset.data.body_link_pos_w[:, w_ids]
    y = torch.zeros(B, P, 3, device=env.device)
    y[..., 1] = 1.0
    wn = apply(asset.data.body_link_quat_w[:, w_ids], y)
    gap = _point_cylinder_gap(pts, wp.unsqueeze(2), wn.unsqueeze(2), wheel_radius, wheel_half_len).min(dim=2)[0]
    gap = (gap - rad.view(1, P)).clamp_min(float(min_gap))
    return torch.square(torch.relu(float(safe_gap) - gap) / float(safe_gap)).sum(dim=1)


def wheel_speed_band(
    env: "ManagerBasedRlEnv",
    speed_soft: float,
    speed_limit: float,
    max_excess: float = 2.0,
    asset_cfg: SceneEntityCfg = _WHEEL_JOINTS_CFG,
) -> torch.Tensor:
    """Wheel speed in the top band, ground or air: ``mean over wheels of
    min(relu(|w| - speed_soft) / (speed_limit - speed_soft), max_excess)^2``: 0 below ``speed_soft``, 1 at
    ``speed_limit``. Use a negative weight.

    The judges count a wheel above 40 rad/s as derating. The policies run there most of the time (mean 38.3,
    p99 41.4 rad/s on the flat dash; above 40 rad/s 57 % of the time in 12.2), and :func:`wheel_speed_excess`
    (from 41 rad/s) and ``wheel_over_no_load`` (from 45) do not reach that band. Starting below the limit leaves
    the policy room to stay under it with noise, pushes and touchdowns."""
    asset: Entity = env.scene[asset_cfg.name]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids].abs()
    x = torch.relu(w - float(speed_soft)) / max(float(speed_limit) - float(speed_soft), 1e-6)
    return torch.square(torch.clamp(x, max=float(max_excess))).mean(dim=1)


def wheel_idle_spin(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    speed_lo: float = 32.0,
    speed_hi: float = 38.0,
    drive_ref: float = 2.0,
    contact_force: float = 10.0,
    asset_cfg: SceneEntityCfg = _WHEEL_JOINTS_CFG,
) -> torch.Tensor:
    """A stance wheel spinning fast without pushing: ``mean over wheels of contact * gate(|w|) *
    relu(1 - drive / drive_ref)``, with ``drive = sign(w) tau - b |w| - f`` [N.m] the motor torque left after the
    wheel joint's damping ``b`` and frictionloss ``f`` (from the compiled model), i.e. the torque that reaches the
    ground (force = drive / 0.086 m), and ``gate`` 0 below ``speed_lo``, 1 above ``speed_hi`` rad/s. Use a negative
    weight.

    At 38 rad/s the DcMotor gives at most 14 (1 - 38/45) = 2.2 N.m, of which damping and friction take 1.5: ~8 N of
    thrust per wheel; at 30 rad/s ~40 N, at 20 rad/s ~80 N. A6 (phase2_split_vpies_progress.md 4.5): wheels at
    33-34 rad/s, ~2 N.m of torque, ~1.85 of it losses, net ground torque ~0. A stance wheel near its top speed only
    burns power; the push comes when the leg sweeps the axle back and the wheel turns slower with torque left."""
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    key = tuple(jids) if not isinstance(jids, slice) else "all"
    cache = env.__dict__.setdefault("_xt_wheel_loss", {})
    if key not in cache:
        m = env.sim.mj_model
        names = [asset.joint_names[j] for j in (range(len(asset.joint_names)) if key == "all" else jids)]
        dof = [int(m.joint(f"{asset_cfg.name}/{n}").dofadr[0]) for n in names]
        cache[key] = (torch.tensor(m.dof_damping[dof], dtype=torch.float32, device=env.device),
                      torch.tensor(m.dof_frictionloss[dof], dtype=torch.float32, device=env.device))
    b, f = cache[key]
    contact: ContactSensor = env.scene[sensor_name]
    fh = contact.data.force_history
    assert fh is not None
    on = (torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > float(contact_force)).float()
    w = asset.data.joint_vel[:, jids]
    tau = asset.data.qfrc_actuator[:, jids]
    drive = torch.sign(w) * tau - b * w.abs() - f
    gate = torch.clamp((w.abs() - float(speed_lo)) / max(float(speed_hi) - float(speed_lo), 1e-6), 0.0, 1.0)
    return (on * gate * torch.relu(1.0 - drive / float(drive_ref))).mean(dim=1)


# --------------------------------------------------------------------------- #
# Drive posture: thigh sweeps, knee stays extended in stance, stance wheel pushes
# --------------------------------------------------------------------------- #
def _stance_mask(env: "ManagerBasedRlEnv", sensor_name: str, contact_force: float) -> torch.Tensor:
    """``[B, 4]`` float: wheel on the ground this policy step (any force-history sample above ``contact_force``)."""
    fh = env.scene[sensor_name].data.force_history
    assert fh is not None
    return (torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > float(contact_force)).float()


def stance_knee_band(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    q_lower: float = -1.45,
    q_upper: float = -1.15,
    scale: float = 0.15,
    max_excess: float = 2.0,
    v0: float = 4.0,
    v1: float = 5.0,
    terrains: tuple[str, ...] = (),
    contact_force: float = 10.0,
) -> torch.Tensor:
    """Stance knee outside the band ``[q_lower, q_upper]`` [rad]: ``mean over stance legs of
    min((relu(q_lower - q) + relu(q - q_upper)) / scale, max_excess)^2``, times :func:`speed_gate` (``v0 -> v1``) and,
    if ``terrains`` is given, only on those columns. The calf angle is negative and more negative = more bent (range
    -2.80 .. -0.86). ``asset_cfg.joint_ids``: the four calf joints in contact order (FL, FR, RL, RR). Use a negative
    weight.

    Both ends from the dhav1w.xml kinematics (front leg, thigh at its stance mean 0.77):

    * too bent (below ``q_lower``): the thigh sweeps the axle back by the hip-to-axle height per radian, 0.329 m/rad at
      -1.60 (model_4400's stance, 5.22 m/s) against 0.363 at -1.36 (clear_6800's, 5.37 m/s), and the body rides lower;
    * too straight (above ``q_upper``): the thigh gains little more (0.385 m/rad at -1.15, 0.397 at -0.95) while the
      knee's stroke, the leg length it changes per radian, collapses (0.123 m/rad at -1.36, 0.082 at -1.15, 0.040 at
      -0.95): the stance leg loses its spring (the compression and re-extension of the spring-mass model of running)
      and its late-stance push, landings pass stiffly into the body, and small knee motions no longer set the height.

    Only stance is charged, and only at speed: the swing fold and the touchdown's compliance are free, and on obstacles
    the knee may go where it needs (``terrains``)."""
    asset: Entity = env.scene[asset_cfg.name]
    on = _stance_mask(env, sensor_name, contact_force)
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    out = torch.relu(float(q_lower) - q) + torch.relu(q - float(q_upper))
    x = torch.clamp(out / float(scale), max=float(max_excess))
    n = on.sum(dim=1).clamp(min=1.0)
    gate = speed_gate(env, command_name, v0, v1)
    if terrains:
        gate = gate * _terrain_mask(env, terrains).float()
    return gate * (torch.square(x) * on).sum(dim=1) / n


def stance_thigh_sweep(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    thigh_body_cfg: SceneEntityCfg,
    thigh_joint_cfg: SceneEntityCfg,
    site_cfg: SceneEntityCfg,
    max_rate: float = 3.0,
    v0: float = 3.5,
    v1: float = 4.5,
    contact_force: float = 10.0,
) -> torch.Tensor:
    """The backward axle speed the THIGH alone produces while the wheel is on the ground: per stance leg
    ``clamp(-((qd_thigh a) x (p_axle - p_thigh)) . heading, 0, max_rate) / max_rate``, ``a`` the thigh joint axis
    (the thigh link's y axis) in the world; mean over stance legs, times :func:`speed_gate`. In [0, 1]; positive
    weight. ``*_cfg``: thigh links, thigh joints and axle sites in contact order (FL, FR, RL, RR).

    ``stance_retraction`` pays the axle's net backward speed whatever joint makes it; this pays the thigh's part,
    so the sweep moves onto the joint with headroom. Why: the thigh uses ~0.31 of its speed range and 55-70 % of its
    torque (p99) while the knee runs at ~0.70 of its zero-torque speed (REPORT_stage_analysis.md 7.4); A6's jump
    5.34 -> 5.72 m/s came with the thigh's stance axle speed 2.02 -> 2.76 m/s front, 1.47 -> 2.17 rear, the knee's
    part near 0 (phase2_split_vpies_progress.md 4.4); the 7.8 m/s policy drives its stride with the thigh. Shin et
    al. 2023 (HOUND): spread the work over the motors so none sits on its torque-speed limit. A knee working against
    the thigh lowers the net sweep, which ``stance_retraction`` and ``swing_negative_work`` still see."""
    from mjlab.utils.lab_api.math import quat_apply  # noqa: PLC0415

    asset: Entity = env.scene[thigh_body_cfg.name]
    on = _stance_mask(env, sensor_name, contact_force)
    B = on.shape[0]
    quat = asset.data.body_link_quat_w[:, thigh_body_cfg.body_ids]  # [B, 4, 4]
    W = quat.shape[1]
    y = torch.zeros(B * W, 3, device=env.device)
    y[:, 1] = 1.0
    axis = quat_apply(quat.reshape(-1, 4), y).view(B, W, 3)
    r = asset.data.site_pos_w[:, site_cfg.site_ids] - asset.data.body_link_pos_w[:, thigh_body_cfg.body_ids]
    qd = asset.data.joint_vel[:, thigh_joint_cfg.joint_ids]
    v = torch.cross(qd.unsqueeze(-1) * axis, r, dim=-1)
    yaw = asset.data.heading_w
    fwd = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)
    sweep = torch.clamp(-(v[..., :2] * fwd.unsqueeze(1)).sum(-1), 0.0, float(max_rate)) / float(max_rate)
    n = on.sum(dim=1).clamp(min=1.0)
    return speed_gate(env, command_name, v0, v1) * (sweep * on).sum(dim=1) / n


def stance_wheel_drive(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    wheel_cfg: SceneEntityCfg,
    site_cfg: SceneEntityCfg,
    body_cfg: SceneEntityCfg,
    drive_ref: float = 3.0,
    slip_scale: float = 0.5,
    wheel_radius: float = 0.086,
    v0: float = 3.5,
    v1: float = 4.5,
    contact_force: float = 10.0,
) -> torch.Tensor:
    """Forward push of the stance wheels: per stance wheel rolling forward, ``clamp(drive / drive_ref, 0, 1) *
    grip``, with ``drive = sign(w) tau - b |w| - f`` [N.m] the motor torque left after the wheel joint's damping and
    frictionloss (compiled model), i.e. the torque that reaches the ground (force = drive / 0.086 m), and ``grip =
    exp(-(|v_patch| / slip_scale)^2)`` (a skidding wheel scores ~0, as in :func:`stance_wheel_headroom`); mean over
    stance wheels, times :func:`speed_gate`. In [0, 1]; positive weight. ``*_cfg``: wheel joints, axle sites and wheel
    bodies in contact order.

    The positive counterpart of :func:`wheel_idle_spin`. A rolling wheel's ground force is its net torque over the
    radius: ~8 N at 38 rad/s, ~40 N at 30, ~80 N at 20 (DcMotor 14 (1 - w/45) N.m minus 0.034 w + 0.2). A wheel
    pushes only if the leg sweeps its axle back so it turns slower in stance and the motor keeps torque: the legs
    set the wheel's ground speed, the wheel motor makes the force (hybrid driving and stepping as one motion,
    Bjelonic et al. RA-L 2019 / 2020; A6 measured ~0 net ground torque at 33-34 rad/s,
    phase2_split_vpies_progress.md 4.5). ``drive_ref`` 3 N.m (~35 N) is about what the curve leaves at 30 rad/s."""
    asset: Entity = env.scene[wheel_cfg.name]
    jids = wheel_cfg.joint_ids
    key = tuple(jids) if not isinstance(jids, slice) else "all"
    cache = env.__dict__.setdefault("_xt_wheel_loss", {})
    if key not in cache:
        m = env.sim.mj_model
        names = [asset.joint_names[j] for j in (range(len(asset.joint_names)) if key == "all" else jids)]
        dof = [int(m.joint(f"{wheel_cfg.name}/{n}").dofadr[0]) for n in names]
        cache[key] = (torch.tensor(m.dof_damping[dof], dtype=torch.float32, device=env.device),
                      torch.tensor(m.dof_frictionloss[dof], dtype=torch.float32, device=env.device))
    b, f = cache[key]
    on = _stance_mask(env, sensor_name, contact_force)
    w = asset.data.joint_vel[:, jids]
    tau = asset.data.qfrc_actuator[:, jids]
    drive = torch.sign(w) * tau - b * w.abs() - f
    v_axle = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :]
    w_wheel = asset.data.body_link_ang_vel_w[:, body_cfg.body_ids, :]
    down = torch.zeros_like(w_wheel)
    down[..., 2] = -float(wheel_radius)
    rim = torch.cross(w_wheel, down, dim=-1)  # contact point velocity relative to the axle
    yaw = asset.data.heading_w
    fwd = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1).unsqueeze(1)
    rolling_fwd = ((rim[..., :2] * fwd).sum(-1) < 0.0).float()  # rolling forward: the rim moves back at the ground
    grip = torch.exp(-torch.square(torch.norm((v_axle + rim)[..., :2], dim=-1) / float(slip_scale)))
    push = torch.clamp(drive / float(drive_ref), 0.0, 1.0) * grip * rolling_fwd
    n = on.sum(dim=1).clamp(min=1.0)
    return speed_gate(env, command_name, v0, v1) * (push * on).sum(dim=1) / n


def leg_load_balance(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    command_name: str,
    tau_s: float = 0.5,
    dead_zone: float = 0.2,
    max_excess: float = 1.0,
    min_cmd: float = 1.0,
) -> torch.Tensor:
    """Uneven load between the legs, per motor type, averaged over strides: for each type (hip, thigh, calf, wheel)
    the coefficient of variation across the four legs of ``u = sqrt(EMA((tau / tau_avail)^2))``, the RMS torque use of
    each motor over the last ~``tau_s`` (torque over what the motor can give at its current speed, the measured curve
    for the legs, :func:`dc_torque_use`); ``sum over types of min(relu(CV - dead_zone), max_excess)``, on envs commanded
    at least ``min_cmd`` m/s. Use a negative weight.

    ``asset_cfg.joint_ids``: 16 joints TYPE-major, each type in leg order (FL, FR, RL, RR): hips, thighs, calves, wheels.

    Why: a motor's heat goes with torque squared, and the fastest robots spread it so no single motor is the
    bottleneck (Shin et al. 2023, HOUND: motor operating-region constraints and a reward that distributes torque over
    the legs). Ours do not: on the flat dash the rear thighs do 6 W of positive work against 24 W front (clear_6800,
    REPORT_stage_analysis.md 7.3); with a corner payload two hips sat at their 40 N.m limit 48 % of the time while the
    others averaged ~9 N.m (12.1). The EMA spans 2-3 strides (5 strides / s), so the trot's own alternation, two legs
    loaded at a time, is not charged, only a leg that carries more over whole strides; the dead zone leaves room for
    the front / rear difference the COM and a payload impose. State: ``env._xt_load_ema`` [B, 16], restarted at each
    episode start."""
    asset: Entity = env.scene[asset_cfg.name]
    use = dc_torque_use(env, asset, asset_cfg.joint_ids)  # [B, 16]
    sq = use * use
    ema = getattr(env, "_xt_load_ema", None)
    if ema is None or ema.shape != sq.shape:
        ema = sq.clone()
    alpha = min(env.step_dt / max(float(tau_s), 1e-6), 1.0)
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    ema = torch.where(fresh, sq, ema + alpha * (sq - ema))
    env._xt_load_ema = ema
    u = torch.sqrt(ema.clamp(min=0.0)).view(-1, 4, 4)  # [B, type, leg]
    mean = u.mean(dim=2)
    cv = u.std(dim=2, unbiased=False) / mean.clamp(min=0.05)
    cv = torch.where(mean > 0.05, cv, torch.zeros_like(cv))  # an idle motor type carries no load to balance
    cost = torch.clamp(cv - float(dead_zone), min=0.0, max=float(max_excess)).sum(dim=1)
    moving = env.command_manager.get_command(command_name)[:, :2].norm(dim=1) >= float(min_cmd)
    return cost * moving.float()


def _moving(env: "ManagerBasedRlEnv", command_name: str, command_threshold: float) -> torch.Tensor:
    """``[B]`` float: 1 where the planar or yaw command is above ``command_threshold``."""
    cmd = env.command_manager.get_command(command_name)
    return ((torch.norm(cmd[:, :2], dim=1) > command_threshold) | (cmd[:, 2].abs() > command_threshold)).float()


def hip_inward(
    env: "ManagerBasedRlEnv",
    max_inward: float = 0.03,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Hip adduction past ``max_inward`` [rad] while moving, ``mean over joints of relu(inward - max_inward)^2``.
    Use a negative weight.

    The hip axis is +x on every leg, so a positive angle moves a left foot outward (+y) and a right foot inward;
    ``inward = -q`` on left legs (names ``FL_`` / ``RL_``), ``+q`` on right legs. csw_sprint_10800 runs its rear
    hips 0.12-0.16 rad inward at speed (A10: 0.06-0.08; DISTIL_PROGRESS.md §7), which narrows the rear track and
    brings the rear wheels under the body."""
    asset: Entity = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    names = list(asset.joint_names[ids]) if isinstance(ids, slice) else [asset.joint_names[i] for i in ids]
    sign = torch.tensor([-1.0 if nm[1] == "L" else 1.0 for nm in names], device=env.device)
    inward = asset.data.joint_pos[:, ids] * sign
    over = torch.clamp(inward - float(max_inward), min=0.0)
    return torch.square(over).mean(dim=1) * _moving(env, command_name, command_threshold)


def joint_band(
    env: "ManagerBasedRlEnv",
    lower: float | None = None,
    upper: float | None = None,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Joint position outside ``[lower, upper]`` [rad] while moving, ``mean over joints of excursion^2``. Use a
    negative weight. A posture band on the average stance, wide enough for the stride's swing to pass through it
    (csw_sprint_10800 starts a dash with its front thighs at 0.29 rad and rear thighs at 0.98, the base 0.43 m high;
    A10 at 0.77 / 0.74 and 0.47 m; DISTIL_PROGRESS.md §7)."""
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    ex = torch.zeros_like(q)
    if lower is not None:
        ex = ex + torch.clamp(float(lower) - q, min=0.0)
    if upper is not None:
        ex = ex + torch.clamp(q - float(upper), min=0.0)
    return torch.square(ex).mean(dim=1) * _moving(env, command_name, command_threshold)


# --------------------------------------------------------------------------- #
# Motor efficiency (DISTIL_PROGRESS.md §8)                                    #
# --------------------------------------------------------------------------- #
def joint_negative_power(
    env: "ManagerBasedRlEnv",
    power_scale: float = 50.0,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Braking work while moving: ``mean over joints of relu(-tau * dq) / power_scale`` [W / W]. Use a negative
    weight.

    In v2 11800's 6 m/s dash the thighs absorb 252 W and deliver 25 W (ratio 10, model_10800: 2.6), at <= 9 rad/s of
    the 24.3 rad/s the measured curve allows: the thigh mostly holds against the calf's stroke. Joint-side torque
    ``qfrc_actuator`` paired with ``joint_vel`` as in :func:`energy_consumption`."""
    asset: Entity = env.scene[asset_cfg.name]
    p = asset.data.qfrc_actuator[:, asset_cfg.joint_ids] * asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.clamp(-p, min=0.0).mean(dim=1) / power_scale * _moving(env, command_name, command_threshold)


def cruise_leg_motion(
    env: "ManagerBasedRlEnv",
    v_lo: float = 0.5,
    v_hi: float = 3.0,
    v_off: float = 3.3,
    max_vy: float = 0.2,
    max_wz: float = 0.3,
    track_tol: float = 0.25,
    speed_ref: float = 2.0,
    max_value: float = 4.0,
    terrains: tuple[str, ...] = (),
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Leg joint motion during a settled straight cruise, ``min(mean over joints (dq / speed_ref)^2, max_value)``.
    Use a negative weight.

    Active when the commanded vx is in ``[v_lo, v_hi]`` (fading out to ``v_off``), ``|vy|``, ``|wz|`` commands are
    small and the base already moves within ``track_tol`` [m/s] of the command, so the legs stay free to accelerate,
    turn and recover. Up to ~3.2 m/s the wheels alone can hold the speed (rolling at 3 m/s needs ~35 rad/s, under
    ``wheel_speed_band``'s 37 rad/s soft limit; ~80 N of drive against ~26 N of rolling resistance, §7.7), yet v2
    11800 puts 27 % of its power into the legs at 3 m/s. ``terrains`` (empty = every column): only on these
    sub-terrain columns, read on the tile under the base (rough ground still needs the legs)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx = cmd[:, 0]
    gate = torch.clamp((v_off - vx) / max(v_off - v_hi, 1e-6), 0.0, 1.0) * (vx >= v_lo).float()
    gate = gate * ((cmd[:, 1].abs() <= max_vy) & (cmd[:, 2].abs() <= max_wz)).float()
    gate = gate * ((asset.data.root_link_lin_vel_b[:, 0] - vx).abs() <= track_tol).float()
    if terrains:
        gate = gate * _on_columns_under_base(env, terrains, asset_cfg).float()
    dq = asset.data.joint_vel[:, asset_cfg.joint_ids] / speed_ref
    return torch.clamp(torch.square(dq).mean(dim=1), max=max_value) * gate


def _on_columns_under_base(env: "ManagerBasedRlEnv", terrains: tuple[str, ...], asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """``[B]`` bool: the tile under the base belongs to one of the ``terrains`` columns. All True without a
    curriculum terrain (play, flat scenes)."""
    gen = getattr(getattr(env.cfg.scene, "terrain", None), "terrain_generator", None)
    if gen is None or not gen.curriculum or getattr(env.scene, "terrain", None) is None:
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    from .curriculums import tile_at  # noqa: PLC0415

    cols = list(gen.sub_terrains.keys())
    unknown = set(terrains) - set(cols)
    if unknown:
        raise ValueError(f"terrain names {sorted(unknown)} not in sub_terrains {cols}")
    allowed = torch.tensor([cols.index(t) for t in terrains], device=env.device)
    _r, c, on_grid = tile_at(env, env.scene[asset_cfg.name].data.root_link_pos_w[:, :2])
    return on_grid & torch.isin(c, allowed)


def base_height_band(
    env: "ManagerBasedRlEnv",
    height_sensor_name: str,
    target: float,
    band: float,
    scale: float = 0.05,
    spread_full: float | None = None,
    spread_zero: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Base height above the terrain outside ``target +- band`` [m], up or down, standing or moving:
    ``(relu(|h - target| - band) / scale)^2``, upright-gated as :func:`base_height_moving`. Use a negative weight.

    ``spread_full`` / ``spread_zero`` (None = off): fade the term from 1 to 0 as the spread (max - min) of the
    sensor's ray heights grows from ``spread_full`` to ``spread_zero`` [m]. Over blocks, steps and bars the ground
    under the base moves while the body stays level (v2 11800 on 10 cm blocks: 5-95 % of the height 0.375-0.507 m
    around a 0.447 mean), so without the gate the term charges the terrain, not the posture: the first wrapper run
    logged -4.8 /s on it against +1.25 for forward tracking.

    :func:`base_height_moving` is a reward peak that acts only with a command and goes flat ~10 cm off target; this
    charges a sag (10 kg forward COM: 0.414 m in v2 11800) or a rise in proportion, also when standing. The dhav1w
    model stands 0.4405 m at the default pose (FK, all four wheels grounded)."""
    asset: Entity = env.scene[asset_cfg.name]
    rays = env.scene[height_sensor_name].data.heights
    h = rays.mean(dim=1)
    upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    out = torch.square(torch.relu((h - target).abs() - band) / scale) * upright
    if spread_full is not None and spread_zero is not None:
        spread = rays.max(dim=1).values - rays.min(dim=1).values
        out = out * torch.clamp((spread_zero - spread) / (spread_zero - spread_full), 0.0, 1.0)
    return out
