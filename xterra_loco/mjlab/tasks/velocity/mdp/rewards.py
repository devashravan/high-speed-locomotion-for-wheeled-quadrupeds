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


def riser_any(env: ManagerBasedRlEnv, wheels: tuple[int, ...] | None = None) -> torch.Tensor:
    """``[B]`` bool: any wheel flagged, from the latest riser_state (zeros before the first).

    ``wheels``: only these wheels count (contact-sensor order FL, FR, RL, RR,
    e.g. ``(0, 1)`` for the front pair); None counts all four.
    """
    cache = getattr(env, "_xt_riser", None)
    if cache is None or cache.get("n") != env.num_envs:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    latch = cache["latch"] if wheels is None else cache["latch"][:, list(wheels)]
    return latch.any(dim=1)


def stance_symmetry(
    env: ManagerBasedRlEnv,
    command_name: str,
    max_cmd: float = 0.3,
) -> torch.Tensor:
    """L1 left/right mismatch of the raw leg targets (hip sign mirrored, thigh and
    calf equal) for (near-)straight commands (|vy_cmd|, |wz_cmd| <= ``max_cmd``)
    while no riser is flagged. Wheels are exempt: a wheel differential is how a
    yaw disturbance is countered. model_7299 held a lopsided rear stance
    (thigh RL -1.0 vs RR -0.53 raw) that is yaw-neutral in MuJoCo-Warp but turns
    left in MuJoCo; this removes the cause, ``constant_yaw_moment`` teaches the
    correction."""
    a = env.action_manager.action
    mirror = torch.tensor([-1.0, 1.0, 1.0], device=a.device)
    err = (a[:, 0:3] - a[:, 4:7] * mirror).abs().sum(dim=1) + (a[:, 8:11] - a[:, 12:15] * mirror).abs().sum(dim=1)
    cmd = env.command_manager.get_command(command_name)
    straight = (cmd[:, 1].abs() <= max_cmd) & (cmd[:, 2].abs() <= max_cmd)
    return err * straight.float() * (~riser_any(env)).float()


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
    contact: ContactSensor = env.scene[sensor_name]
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
    vy = env.command_manager.get_command(command_name)[:, 1].abs()
    return (sync * asyncr) * (vy > vy_threshold).float()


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
    under_height_gain: float = 0.0,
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

    ``under_height_gain`` is the mirror: ``gain * max(0, -err)``, so sagging
    BELOW the target has a non-vanishing gradient at zero. Without it the
    trunk crouched ~12 cm at 3.5-4 m/s for ~0.08/s. Default 0.0 is a no-op.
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
    if under_height_gain > 0.0:
        reward = reward + under_height_gain * (-err).clamp(min=0.0)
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


def hip_action_when_straight(
    env: ManagerBasedRlEnv,
    command_name: str,
    action_term_names: tuple[str, ...] | list[str],
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """``sum(a_hip^2)`` over the hip column of each leg action term, only while
    the command asks for no lateral and no yaw motion (``|vy_cmd|`` and
    ``|wz_cmd|`` both below ``command_threshold``).

    Driving straight and standing need no hip abduction; under a lateral or
    yaw command the hips are free, since stepping sideways and turning use
    them. Raw actions, so 0 is the default hip target. The hip is local index 0
    of each ``Pos_{leg}`` term (``actuator_names=(hip, thigh, calf)``).
    """
    cols = _action_term_cols(env, tuple(action_term_names), local_index=0)
    hip = env.action_manager.action[:, cols]
    cmd = env.command_manager.get_command(command_name)
    straight = (cmd[:, 1].abs() < command_threshold) & (cmd[:, 2].abs() < command_threshold)
    return torch.sum(torch.square(hip), dim=1) * straight.float()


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
    riser_wheels: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """L2 leg-pose deviation that scales differently while running vs standing.

    ``riser_relax``: scaled by ``1 - riser_relax`` while a riser is flagged (a
    raised knee is the point of stepping). ``riser_wheels``: only flags on
    these wheels relax it (contact-sensor order FL, FR, RL, RR; e.g. ``(0, 1)``
    for a front-leg term); None relaxes on any wheel. ``speed_relax``: scaled by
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
        reward = torch.where(riser_any(env, riser_wheels), reward * (1.0 - riser_relax), reward)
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
    gate_on: str = "vx",
    yaw_radius: float = 0.3,
    split_speed: float = 0.0,
) -> torch.Tensor:
    """``[B]`` in [0, 1]: 0 up to a commanded speed of ``v0``, 1 from ``v1`` on.

    ``gate_on`` picks the commanded speed: ``"vx"`` (default) is |vx|;
    ``"moving"`` is ``max(||(vx, vy)||, |wz| * yaw_radius)``, so a pure
    lateral or pure yaw command opens the gate too (a turn in place at
    ``wz`` moves a wheel ``yaw_radius`` m from the centre at ``|wz| *
    yaw_radius`` m/s); ``"legs"`` is the legs' share of the command under
    the split-head actor's split, ``||(max(|vx| - split_speed, 0), vy)||``:
    the wheels carry |vx| up to ``split_speed`` m/s and turn the robot, the
    legs the rest of vx and all of vy (``rl/split_vpies.py``).

    Keyed on the COMMAND, not the body speed, so the policy can see the regime
    it is paid for. The wheels roll out at 40 rad/s x 0.086 m = 3.44 m/s and
    above 45 rad/s a grounded wheel is forced to brake (``dc_motor_clip``'s
    torque ceiling goes negative past the no-load speed), so from ~3.9 m/s the
    legs have to carry the robot: wheels held in stance, flight phases.
    """
    cmd = env.command_manager.get_command(command_name)
    if gate_on == "vx":
        speed = cmd[:, 0].abs()
    elif gate_on == "moving":
        speed = torch.maximum(torch.linalg.norm(cmd[:, :2], dim=1), cmd[:, 2].abs() * yaw_radius)
    elif gate_on == "legs":
        if split_speed <= 0.0:
            raise ValueError("speed_gate: gate_on='legs' needs split_speed > 0")
        leg_vx = torch.clamp(cmd[:, 0].abs() - split_speed, min=0.0)
        speed = torch.sqrt(leg_vx * leg_vx + cmd[:, 1] * cmd[:, 1])
    else:
        raise ValueError(f"speed_gate: gate_on must be 'vx', 'moving' or 'legs', got {gate_on!r}")
    return torch.clamp((speed - v0) / max(v1 - v0, 1e-6), min=0.0, max=1.0)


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
    return speed_gate(env, command_name, v0, v1) * _pair_gait(
        env, sensor_name, ((0, 1), (2, 3)), std, max_err, overlap_tol
    )


def trot_gait(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    std: float = 0.1,
    max_err: float = 0.2,
    min_air: float = 0.06,
    gate_on: str = "vx",
    split_speed: float = 0.0,
) -> torch.Tensor:
    """Clock-free trot guidance, paid in proportion to :func:`speed_gate`.

    Pays only in diagonal support: one diagonal pair (FL-RR or FR-RL) fully
    down while the other is fully in the air, ramped by the airborne pair's
    shorter air time up to ``min_air`` s, times how well each pair's two
    wheels share their air and contact times. All four down, all four up (a
    hop) or a single lifted wheel pays 0, so a whole-body bounce or a
    millimetre wobble earns nothing. Each stance pair has a wheel on each side
    and at each end, so the trunk neither yaws nor pitches much: the
    alternating skating stroke. In [0, 1].
    """
    contact: ContactSensor = env.scene[sensor_name]
    air = contact.data.current_air_time
    con = contact.data.current_contact_time
    assert air is not None and con is not None
    down = con > 0.0
    m2 = max_err ** 2

    def _sync(a, b):
        e = (torch.clip(torch.square(air[:, a] - air[:, b]), max=m2)
             + torch.clip(torch.square(con[:, a] - con[:, b]), max=m2))
        return torch.exp(-e / std)

    a_down, b_down = down[:, 0] & down[:, 3], down[:, 1] & down[:, 2]
    a_air, b_air = ~down[:, 0] & ~down[:, 3], ~down[:, 1] & ~down[:, 2]
    a_swing = torch.minimum(air[:, 0], air[:, 3])
    b_swing = torch.minimum(air[:, 1], air[:, 2])
    swing = torch.where(a_air & b_down, a_swing, torch.where(b_air & a_down, b_swing, 0.0))
    ramp = torch.clamp(swing / min_air, max=1.0)
    gate = speed_gate(env, command_name, v0, v1, gate_on, split_speed=split_speed)
    return gate * ramp * _sync(0, 3) * _sync(1, 2)


def _pair_gait(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    pairs: tuple[tuple[int, int], tuple[int, int]],
    std: float,
    max_err: float,
    overlap_tol: float,
) -> torch.Tensor:
    """``sync(pair 0) * sync(pair 1) * (1 - overlap)`` for :func:`bound_gait` and
    :func:`trot_gait`; wheel order in the contact sensor: FL, FR, RL, RR."""
    contact: ContactSensor = env.scene[sensor_name]
    air = contact.data.current_air_time
    con = contact.data.current_contact_time
    assert air is not None and con is not None
    m2 = max_err ** 2

    def _sync(a, b):
        e = (torch.clip(torch.square(air[:, a] - air[:, b]), max=m2)
             + torch.clip(torch.square(con[:, a] - con[:, b]), max=m2))
        return torch.exp(-e / std)

    sync = _sync(*pairs[0]) * _sync(*pairs[1])
    both_down = torch.minimum(torch.minimum(con[:, 0], con[:, 1]),
                              torch.minimum(con[:, 2], con[:, 3]))
    overlap = torch.clamp(both_down / overlap_tol, max=1.0)
    return sync * (1.0 - overlap)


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


# --------------------------------------------------------------------------- #
# Past the rolling limit: leg-assisted skating stroke                          #
# --------------------------------------------------------------------------- #
# A non-slipping wheel pushes the robot with only tau / R, and its motor's
# torque ceiling 14 (1 - w / 45) N m runs out near the rolling top speed (and
# turns into braking past 45 rad/s). Faster than that, a stance leg has to
# sweep its axle BACKWARD so the wheel rolls slower than the body, where the
# motor still has torque, then lift for the forward swing. All terms below are
# paid in proportion to :func:`speed_gate` (on the command), so they are 0
# below its ``v0``. Site, wheel-joint and contact-sensor orders must all be
# FL, FR, RL, RR; wheel speed is positive rolling forward (as in wheel_slip).


def wheel_contact_slip(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    wheel_body_cfg: SceneEntityCfg,
    wheel_radius: float = 0.086,
    contact_force: float = 10.0,
    max_slip: float = 5.0,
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
    Use with a negative weight."""
    asset: Entity = env.scene[site_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    assert fh is not None
    in_contact = torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > contact_force  # [B, W]
    v = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :]  # [B, W, 3]
    w = asset.data.body_link_ang_vel_w[:, wheel_body_cfg.body_ids, :]  # [B, W, 3]
    # omega x (0, 0, -R) = (-R w_y, R w_x, 0)
    vx = v[..., 0] - wheel_radius * w[..., 1]
    vy = v[..., 1] + wheel_radius * w[..., 0]
    slip = torch.clamp(torch.sqrt(vx * vx + vy * vy), max=max_slip)
    return torch.sum(slip * in_contact.float(), dim=1)


def _grounded_axles(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    contact_force: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(in_contact [B, W] bool, axle velocity in the base frame [B, W, 3])``;
    a wheel is in contact if its force exceeded ``contact_force`` at any
    substep of the sensor history."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[site_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    assert fh is not None
    in_contact = torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > contact_force
    v_w = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :]
    B, W, _ = v_w.shape
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(B, W, 4)
    v_b = quat_apply_inverse(quat.reshape(-1, 4), v_w.reshape(-1, 3)).view(B, W, 3)
    return in_contact, v_b


def stance_retraction(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    max_rate: float = 2.0,
    contact_force: float = 10.0,
) -> torch.Tensor:
    """Leg propulsion (soumil's Stage 5b): how much faster the body moves than
    the axles of its grounded wheels, x :func:`speed_gate`.

    ``mean over contact wheels of clamp(v_base_x - v_axle_x, 0, max_rate)``,
    both along base x. Pure rolling scores 0; a stance leg sweeping its axle
    backward scores its sweep speed. A leg that swings forward on the ground
    has to over-spin its wheel, which brakes, so the gradient leads to lifting
    it for the forward swing: a stride, with no clock.
    """
    asset: Entity = env.scene[site_cfg.name]
    in_contact, v_b = _grounded_axles(env, sensor_name, site_cfg, contact_force)
    v_base = asset.data.root_link_lin_vel_b[:, 0:1]
    retract = torch.clamp(v_base - v_b[..., 0], min=0.0, max=max_rate) * in_contact.float()
    n = in_contact.float().sum(dim=1).clamp(min=1.0)
    return speed_gate(env, command_name, v0, v1) * retract.sum(dim=1) / n


def stance_retraction_to_command(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    max_rate: float = 2.0,
    contact_force: float = 10.0,
    margin: float = 0.2,
) -> torch.Tensor:
    """:func:`stance_retraction` that stops paying past the command: x
    ``clamp((vx_cmd + margin - vx) / (2 margin), 0, 1)``, so full pay up to
    ``margin`` m/s below the commanded vx, half at the command, none from
    ``margin`` above it.

    The plain term pays leg push whatever the command is, so with the gate
    fully on a hard stroke earns the same on a 4 m/s command as on a 5 m/s
    one: the fifth run's model_1999 ran 4.57 m/s on a 4 m/s command.
    """
    asset: Entity = env.scene[site_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    room = torch.clamp((cmd + margin - vx) / (2.0 * margin), min=0.0, max=1.0)
    return room * stance_retraction(
        env, sensor_name, site_cfg, command_name, v0, v1, max_rate, contact_force
    )


def stance_retraction_per_wheel(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    max_rate: float = 3.5,
    contact_force: float = 10.0,
    margin: float = 0.2,
) -> torch.Tensor:
    """Leg propulsion paid wheel by wheel: ``mean over ALL wheels of contact x
    clamp(v_base_x - v_axle_x, 0, max_rate)`` [m/s], x :func:`speed_gate`, x
    :func:`stance_retraction_to_command`'s fade past the command.

    :func:`stance_retraction` averages over whichever wheels are down, so one
    fast rear sweep pays the same with or without a slow front one, and time
    on the ground pays nothing. Here every wheel earns its own sweep for as
    long as it is down: a slow leg and a short stance both show. Phase 3's
    run-7 model_600 at 4.93 m/s swept its front axles at 1.34 m/s and its
    rear at 1.88 m/s for ~60 ms of a 270 ms stride; the front axles then
    crossed the ground at 3.56 m/s, past where a wheel can push, and braked
    by as much as the rear pushed (-12 N against +12 N).
    """
    asset: Entity = env.scene[site_cfg.name]
    in_contact, v_b = _grounded_axles(env, sensor_name, site_cfg, contact_force)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    retract = torch.clamp(vx.unsqueeze(1) - v_b[..., 0], min=0.0, max=max_rate)
    cmd = env.command_manager.get_command(command_name)[:, 0]
    room = torch.clamp((cmd + margin - vx) / (2.0 * margin), min=0.0, max=1.0)
    paid = (retract * in_contact.float()).mean(dim=1)
    return speed_gate(env, command_name, v0, v1) * room * paid


def stance_thigh_power(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    joint_cfg: SceneEntityCfg,
    command_name: str,
    wheels: tuple[int, ...] = (0, 1),
    v0: float = 3.2,
    v1: float = 4.2,
    max_power: float = 150.0,
    contact_force: float = 10.0,
    margin: float = 0.2,
    slip_site_cfg: SceneEntityCfg | None = None,
    slip_wheel_body_cfg: SceneEntityCfg | None = None,
    max_slip: float = 0.2,
    wheel_radius: float = 0.086,
) -> torch.Tensor:
    """Optional no-slip gate (``slip_site_cfg`` = the four axle sites and
    ``slip_wheel_body_cfg`` = the four wheel bodies, FL FR RL RR; None = off):
    each leg's power is scaled by ``clamp(1 - s / max_slip, 0, 1)``, with ``s``
    its wheel's contact-point sliding speed (as :func:`wheel_contact_slip`),
    so thigh work that only spins a slipping wheel earns nothing.

    Thigh motors driving the stance sweep [W]: ``sum over the legs in
    ``wheels`` of contact x clamp(tau_thigh * w_thigh, -max_power, max_power)``,
    x :func:`speed_gate`, x :func:`stance_retraction_to_command`'s fade past
    the command. ``joint_cfg`` holds the four thigh joints in wheel order
    (``preserve_order``); ``wheels`` indexes both them and the contact sensor.

    Signed: a thigh that resists its own sweep (the ground drags the leg back
    and the motor holds against it) is charged, so a tucked, dragged leg earns
    nothing. Phase 3's run-7 model_600 at 4.93 m/s held its front thighs at
    -5..-10 N m through a 4.6 rad/s stance sweep (-12.8 W, time-averaged over
    both front legs) while its rear thighs drove theirs (+17 W). With a fixed
    torque added to the front thighs in stance (plain MuJoCo, 5.5 m/s
    command): -10 N m 4.67 m/s (-17 W), +10 N m 5.15 m/s (-5 W), +20 N m
    5.34 m/s (+11 W); +10 N m on the rear thighs changed nothing.
    """
    asset: Entity = env.scene[joint_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    assert fh is not None
    idx = list(wheels)
    in_contact = (torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > contact_force)[:, idx]
    joint_ids = joint_cfg.joint_ids
    tau = asset.data.qfrc_actuator[:, joint_ids][:, idx]
    omega = asset.data.joint_vel[:, joint_ids][:, idx]
    power = torch.clamp(tau * omega, min=-max_power, max=max_power) * in_contact.float()
    if slip_site_cfg is not None and slip_wheel_body_cfg is not None:
        v = asset.data.site_lin_vel_w[:, slip_site_cfg.site_ids, :][:, idx]
        w = asset.data.body_link_ang_vel_w[:, slip_wheel_body_cfg.body_ids, :][:, idx]
        sx = v[..., 0] - wheel_radius * w[..., 1]
        sy = v[..., 1] + wheel_radius * w[..., 0]
        slip = torch.sqrt(sx * sx + sy * sy)
        power = power * torch.clamp(1.0 - slip / max_slip, min=0.0, max=1.0)
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    room = torch.clamp((cmd + margin - vx) / (2.0 * margin), min=0.0, max=1.0)
    return speed_gate(env, command_name, v0, v1) * room * power.sum(dim=1)


def wheel_air_time(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    min_air: float = 0.08,
    max_air: float = 0.25,
    gate_on: str = "vx",
    split_speed: float = 0.0,
    stall_cfg: dict | None = None,
    stall_max_air: float | None = None,
    fast_speeds: tuple[float, float] | None = None,
    fast_max_air: float | None = None,
) -> torch.Tensor:
    """``fast_speeds`` = (v_lo, v_hi) with ``fast_max_air`` (both None =
    unchanged): the cap blends from ``max_air`` at a forward command
    |cmd_x| <= v_lo to ``fast_max_air`` at >= v_hi (:func:`_speed_blend`).
    Pay per wheel-second is about ``f x min(T_air - min_air, cap - min_air)``
    at stride rate f: with a cap above the swing a stride takes, fewer and
    longer swings earn more; capped at the swing of the target cadence, more
    strides earn more. A4 model_300 at 5.7 m/s: knee on its torque-speed
    curve 35 % of the swing, 4 % of the stance, no wheel down 53 % of the time.

    Swing time paid once per touchdown, x :func:`speed_gate`: sum over the
    wheels landing this step of ``clamp(last_air_time - min_air, 0,
    max_air - min_air)``. A lift shorter than ``min_air`` s (a wobble) pays
    nothing; holding a wheel up past ``max_air`` earns nothing extra. The
    swing half of a stride, the counterpart of :func:`stance_retraction`.
    With ``stall_cfg`` (the params of :func:`wheel_stall`), a swing that
    started from a stall is paid in full whatever the gate.
    ``stall_max_air`` (needs ``stall_cfg``; None = ``max_air``): the cap for
    those stall swings only, so ordinary swings can be capped short while a
    lift over an obstacle edge keeps its longer pay.
    In [0, 4 (max_air - min_air)] on a touchdown step, else 0."""
    sensor: ContactSensor = env.scene[sensor_name]
    last_air = sensor.data.last_air_time
    assert last_air is not None
    landed = sensor.compute_first_contact(env.step_dt).float()
    if fast_speeds is None or fast_max_air is None:
        paid = torch.clamp(last_air - min_air, min=0.0, max=max_air - min_air) * landed
    else:
        a = _speed_blend(env, command_name, *fast_speeds)
        cap = (max_air + a * (fast_max_air - max_air)).unsqueeze(1)
        paid = torch.minimum(torch.clamp(last_air - min_air, min=0.0), cap - min_air) * landed
    if stall_max_air is not None and stall_cfg is not None:
        _, from_stall = _wheel_stall_state(env, **stall_cfg)
        paid_stall = torch.clamp(last_air - min_air, min=0.0, max=stall_max_air - min_air) * landed
        paid = torch.where(from_stall, paid_stall, paid)
    gate = speed_gate(env, command_name, v0, v1, gate_on, split_speed=split_speed)
    return (_stall_open_gate(env, gate, stall_cfg) * paid).sum(dim=1)


def _speed_blend(env: "ManagerBasedRlEnv", command_name: str, v_lo: float, v_hi: float) -> torch.Tensor:
    """``[B]`` in [0, 1]: 0 at a forward command |cmd_x| <= ``v_lo``, 1 at
    >= ``v_hi``, linear between."""
    vx = env.command_manager.get_command(command_name)[:, 0].abs()
    return torch.clamp((vx - v_lo) / max(v_hi - v_lo, 1e-6), min=0.0, max=1.0)


def _terrain_column_value(env: "ManagerBasedRlEnv", default: float, by_column: dict[str, float] | None) -> torch.Tensor:
    """``[B]`` per-env value: ``by_column[name]`` for envs spawned on the
    curriculum terrain column ``name``, ``default`` elsewhere (and everywhere
    when the terrain has no curriculum columns, e.g. play)."""
    out = torch.full((env.num_envs,), float(default), device=env.device)
    if not by_column:
        return out
    terrain = getattr(env.scene, "terrain", None)
    gen = getattr(getattr(env.cfg.scene, "terrain", None), "terrain_generator", None)
    types = getattr(terrain, "terrain_types", None)
    if terrain is None or gen is None or types is None or not gen.curriculum:
        return out
    names = list(gen.sub_terrains.keys())
    for name, value in by_column.items():
        if name in names:
            out = torch.where(types == names.index(name), torch.full_like(out, float(value)), out)
    return out



def swing_clearance(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    height_sensor_name: str,
    site_cfg: SceneEntityCfg,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    wheel_radius: float = 0.086,
    max_height: float = 0.06,
    gate_on: str = "vx",
    split_speed: float = 0.0,
    stall_cfg: dict | None = None,
    stall_max_height: float | None = None,
    max_height_by_column: dict[str, float] | None = None,
    fast_speeds: tuple[float, float] | None = None,
    fast_max_height_by_column: dict[str, float] | None = None,
) -> torch.Tensor:
    """Peak swing height paid once per touchdown, x :func:`speed_gate`.

    ``fast_speeds`` = (v_lo, v_hi) with ``fast_max_height_by_column`` (both
    None = unchanged): per column, the cap blends from its normal value at a
    forward command |cmd_x| <= v_lo to the fast value at >= v_hi (columns not
    named keep their normal cap). Knee travel per swing grows with the lift:
    thigh 0.25 m, calf 0.221 m, stance hip-axle 0.39 m, a lift from the knee
    alone takes ~0.40 rad at 6 cm and ~0.28 rad at 4 cm.

    Optional (both None = unchanged): ``max_height_by_column`` sets the cap
    per curriculum terrain column (``{"flat": 0.04, "uneven": 0.08}``; other
    columns keep ``max_height``); ``stall_max_height`` (needs ``stall_cfg``)
    is the cap for swings that started from a stall.

    Lift = the axle's clearance above the terrain under it (centre ray of
    ``height_sensor_name``, one frame per axle site) minus ``wheel_radius``.
    Each wheel's peak lift over its current swing is kept on the env; on the
    step it lands, ``clamp(peak, 0, max_height)`` is paid and the peak resets.
    Higher steps pay up to ``max_height`` m; holding a wheel up longer pays
    nothing extra (:func:`wheel_air_time` covers swing time). With
    ``stall_cfg`` (the params of :func:`wheel_stall`), a swing that started
    from a stall is paid in full whatever the gate. In
    [0, 4 max_height] on a touchdown step, else 0."""
    contact: ContactSensor = env.scene[sensor_name]
    air = contact.data.current_air_time
    assert air is not None
    height_sensor = env.scene[height_sensor_name]
    heights = height_sensor.data.heights  # [B, F, P] clearance
    heights = heights.view(heights.shape[0], len(site_cfg.site_ids), -1)
    centre = heights[:, :, heights.shape[-1] // 2]
    miss = (height_sensor.data.distances < 0).view_as(heights)[:, :, heights.shape[-1] // 2]
    lift = torch.where(miss, 0.0, centre - wheel_radius)

    peak = getattr(env, "_xt_swing_peak", None)
    if peak is None or peak.shape != lift.shape:
        peak = torch.zeros_like(lift)
    swinging = air > 0.0
    peak = torch.where(swinging, torch.maximum(peak, lift), peak)
    landed = contact.compute_first_contact(env.step_dt)
    fast = fast_speeds is not None and fast_max_height_by_column is not None
    if stall_max_height is None and max_height_by_column is None and not fast:
        paid = torch.clamp(peak, min=0.0, max=max_height) * landed.float()
    else:
        cap = _terrain_column_value(env, max_height, max_height_by_column)
        if fast:
            cap_fast = _terrain_column_value(env, max_height, {**(max_height_by_column or {}), **fast_max_height_by_column})
            cap = cap + _speed_blend(env, command_name, *fast_speeds) * (cap_fast - cap)
        cap = cap.unsqueeze(1)
        lift = torch.clamp(peak, min=0.0)
        paid = torch.minimum(lift, cap)
        if stall_max_height is not None and stall_cfg is not None:
            _, from_stall = _wheel_stall_state(env, **stall_cfg)
            paid = torch.where(from_stall, torch.clamp(lift, max=stall_max_height), paid)
        paid = paid * landed.float()
    # Reset on touchdown, on stance and on episode reset.
    keep = swinging & (env.episode_length_buf > 0).unsqueeze(1)
    env._xt_swing_peak = torch.where(keep, peak, torch.zeros_like(peak))
    gate = speed_gate(env, command_name, v0, v1, gate_on, split_speed=split_speed)
    return (_stall_open_gate(env, gate, stall_cfg) * paid).sum(dim=1)


def _stall_open_gate(env: "ManagerBasedRlEnv", gate: torch.Tensor, stall_cfg: dict | None) -> torch.Tensor:
    """``[B, W]`` per-wheel gate: ``gate`` ([B]), raised to 1 for the wheels
    whose swing started from a stall (:func:`_wheel_stall_state`)."""
    gate = gate.unsqueeze(1)
    if stall_cfg is None:
        return gate
    _, from_stall = _wheel_stall_state(env, **stall_cfg)
    return torch.maximum(gate, from_stall.float())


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


def wheel_braking_slip(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    wheel_radius: float = 0.086,
    contact_force: float = 10.0,
    max_slip: float = 5.0,
    absolute_spin: bool = False,
) -> torch.Tensor:
    """``absolute_spin`` (default False = joint speed, as before): measure
    ``omega`` as the wheel body's spin in the world (:func:`wheel_spin_speed`),
    so a leg sweeping back, which carries the wheel round with it, is not
    counted as skid.

    Power lost to braking skid [W], x :func:`speed_gate`.

    ``sum over contact wheels of F_n * max(0, s * sign(v_fwd))``, with
    ``s = v_fwd - omega R`` the contact patch's speed along base x and
    ``F_n`` the wheel's vertical contact force. Only the patch sliding in the
    direction of travel counts (the ground drags the wheel: a wheel landing
    too slow, or locked); wheel spin (patch sliding backward) still pushes the
    robot and is not charged here. ``s`` is clamped at ``max_slip``.
    """
    asset: Entity = env.scene[site_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    force = sensor.data.force
    assert force is not None
    in_contact, v_b = _grounded_axles(env, sensor_name, site_cfg, contact_force)
    v_fwd = v_b[..., 0]
    if absolute_spin:
        omega = wheel_spin_speed(asset, wheel_cfg, absolute=True)
    else:
        omega = asset.data.joint_vel[:, wheel_cfg.joint_ids]
    slip = torch.clamp((v_fwd - omega * wheel_radius) * torch.sign(v_fwd), min=0.0, max=max_slip)
    f_n = torch.abs(force[..., 2])
    return speed_gate(env, command_name, v0, v1) * torch.sum(f_n * slip * in_contact.float(), dim=1)


def wheel_negative_power(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    contact_force: float = 10.0,
) -> torch.Tensor:
    """Braking power of the grounded wheels' motors [W], x :func:`speed_gate`:
    ``sum over contact wheels of max(0, -tau * omega)``.

    Charges a grounded wheel dragged faster than its motor can drive (past
    45 rad/s the motor can only brake) and a wheel held still or
    counter-rotating in stance (the running stance that uses the wheel as a
    foot), leaving the rolling stroke, where the wheel drives forward. Wheels
    in the air are free, so slowing a swinging wheel down for its touchdown
    costs nothing here.
    """
    asset: Entity = env.scene[wheel_cfg.name]
    in_contact, _ = _grounded_axles(env, sensor_name, site_cfg, contact_force)
    tau = asset.data.qfrc_actuator[:, wheel_cfg.joint_ids]
    omega = asset.data.joint_vel[:, wheel_cfg.joint_ids]
    braking = torch.clamp(-tau * omega, min=0.0) * in_contact.float()
    return speed_gate(env, command_name, v0, v1) * braking.sum(dim=1)


def grounded_axle_overspeed(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    limit: float = 3.07,
    contact_force: float = 10.0,
) -> torch.Tensor:
    """``sum over contact wheels of max(0, |v_axle_x| - limit)`` [m/s], x
    :func:`speed_gate`. A grounded axle that fast is past where its wheel can
    still push, so it should be swept back (slower than the body) or lifted."""
    in_contact, v_b = _grounded_axles(env, sensor_name, site_cfg, contact_force)
    over = torch.clamp(v_b[..., 0].abs() - limit, min=0.0) * in_contact.float()
    return speed_gate(env, command_name, v0, v1) * over.sum(dim=1)


def sprint_speed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    cmd_min: float = 3.5,
    v_floor: float = 3.0,
    v_ceiling: float = 5.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Forward speed above ``v_floor`` [m/s], capped at the command and at
    ``v_ceiling``, on envs commanded at least ``cmd_min`` (soumil). Linear, so
    every 0.1 m/s past the rolling limit pays the same, unlike the tracking
    kernel, which still pays a 3.5 m/s roll most of its value on a 5 m/s
    command. Capped at the command: uncapped, the third Phase 3 run's
    model_1600 ran 4.58 m/s on a 4 m/s command (paid 1.6 vs 1.0 for tracking,
    while the 1.6 m/s-wide x kernel lost only ~13 %)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    v = torch.minimum(asset.data.root_link_lin_vel_b[:, 0], cmd)
    return (cmd >= cmd_min).float() * torch.clamp(v - v_floor, min=0.0, max=v_ceiling - v_floor)


def command_overspeed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    allowance: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Forward speed past the command [m/s], x :func:`speed_gate`:
    ``clamp(vx - vx_cmd - allowance, 0)``. Linear, because the x tracking
    kernel is ``0.4 x cmd`` wide: at a 4.5 m/s command a 0.36 m/s overshoot
    loses only ~4 % of it, and :func:`sprint_speed`'s cap at the command pays
    riding above it (the stride's speed dips then stay over the cap). The
    sixth Phase 3 run's model_800 ran 4.86 m/s on a 4.5 m/s command."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    over = torch.clamp(asset.data.root_link_lin_vel_b[:, 0] - cmd - allowance, min=0.0)
    return speed_gate(env, command_name, v0, v1) * over


# ---------------------------------------------------------------------------
# Split-VPIES stroke stage (phase2_env_cfg_split_vpies_stroke.py)
# ---------------------------------------------------------------------------

_WHEEL_LEG_JOINT_IDS: dict = {}


def wheel_spin_speed(asset: Entity, wheel_cfg: SceneEntityCfg, absolute: bool = True) -> torch.Tensor:
    """Wheel spin about its axle [rad/s], ``[B, W]`` in ``wheel_cfg`` order.

    ``absolute=False``: the wheel JOINT speed (wheel relative to its calf), what
    the wheel motor's velocity loop and torque-speed curve see.

    ``absolute=True``: the spin of the wheel body in the world, which is what
    rolls on the ground: ``qd_wheel + qd_thigh + qd_calf + w_base . axle``. The
    wheel motor sits on the calf, so a leg sweeping back at ``w`` rad/s carries
    the wheel round with it and the rim gains ``w R`` over the joint speed
    (0.86 m/s at 10 rad/s). The thigh, calf and wheel axes are the axle; the
    hip (abduction) axis only tilts it: ``axle = (0, cos q_hip, sin q_hip)`` in
    the base frame. Ported from branch rith-run (checked there against
    ``mj_objectVelocity``; a plain-MuJoCo check on dhav1w.xml agreed to ~1 %).

    Joints must be named ``<LEG>_wheel_joint`` with ``<LEG>_hip_joint``,
    ``<LEG>_thigh_joint`` and ``<LEG>_calf_joint`` on the same leg."""
    wheel_ids = wheel_cfg.joint_ids
    qd = asset.data.joint_vel
    if not absolute:
        return qd[:, wheel_ids]
    names = list(asset.joint_names)
    wheel_names = names[wheel_ids] if isinstance(wheel_ids, slice) else [names[i] for i in wheel_ids]
    key = (id(asset), tuple(wheel_names))
    ids = _WHEEL_LEG_JOINT_IDS.get(key)
    if ids is None:
        assert all(n.endswith("_wheel_joint") for n in wheel_names), wheel_names
        legs = [n[: -len("_wheel_joint")] for n in wheel_names]
        ids = tuple([names.index(f"{leg}_{j}_joint") for leg in legs] for j in ("hip", "thigh", "calf"))
        _WHEEL_LEG_JOINT_IDS[key] = ids
    hip_ids, thigh_ids, calf_ids = ids
    a = asset.data.joint_pos[:, hip_ids]
    w_b = asset.data.root_link_ang_vel_b
    carried = w_b[:, 1:2] * torch.cos(a) + w_b[:, 2:3] * torch.sin(a)
    return qd[:, wheel_ids] + qd[:, thigh_ids] + qd[:, calf_ids] + carried


def touchdown_rim_match(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    site_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    wheel_radius: float = 0.086,
    max_mismatch: float = 2.0,
    height_sensor_name: str | None = None,
    pre_contact_height: float = 0.0,
    pre_weight: float = 0.0,
    v0: float = 0.1,
    v1: float = 0.3,
    gate_on: str = "vx",
    split_speed: float = 0.0,
    absolute_spin: bool = True,
    one_sided: bool = True,
) -> torch.Tensor:
    """Rim speed against the axle's forward ground speed at each wheel's first
    contact [m/s], summed over wheels, x :func:`speed_gate`. Use with a
    negative weight. Ported from branch rith-run (``touchdown_rim_match``).

    ``one_sided`` (default): only a rim SLOWER than the ground is charged,
    ``clamp(v_axle - omega R, 0, max_mismatch)``: the landing that brakes the
    robot. A rim faster than the ground spends the wheel's spin as forward
    thrust and is free (rith-run: a symmetric version taught the front wheels
    to land at 22 instead of 39 rad/s and cost 0.67 m/s per front stance;
    one-sided gave +0.36 m/s front, +0.17 m/s rear). ``absolute_spin``
    (default): ``omega`` is the wheel body's world spin
    (:func:`wheel_spin_speed`), so a leg already retracting at ground speed
    as it lands is not charged. ``pre_contact_height`` > 0 adds the same
    mismatch x ``pre_weight`` for airborne wheels closer than that to the
    terrain (centre ray of ``height_sensor_name``, one frame per axle site,
    as :func:`swing_clearance`), so the signal arrives before the skid.
    ``site_cfg``: the axle sites; ``wheel_cfg``: the wheel joints; both in
    the contact sensor's order (FL, FR, RL, RR)."""
    asset: Entity = env.scene[site_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    heading = asset.data.heading_w
    fwd = torch.stack((torch.cos(heading), torch.sin(heading)), dim=-1)
    v_axle = torch.sum(asset.data.site_lin_vel_w[:, site_cfg.site_ids, :2] * fwd.unsqueeze(1), dim=-1)
    rim = wheel_spin_speed(asset, wheel_cfg, absolute=absolute_spin) * wheel_radius
    if one_sided:
        mis = torch.clamp(v_axle - rim, min=0.0, max=max_mismatch)
    else:
        mis = torch.clamp(torch.abs(rim - v_axle), max=max_mismatch)
    first = contact.compute_first_contact(env.step_dt).float()
    cost = torch.sum(mis * first, dim=1)
    if pre_weight > 0.0 and pre_contact_height > 0.0 and height_sensor_name:
        hs = env.scene[height_sensor_name]
        heights = hs.data.heights.view(env.num_envs, len(site_cfg.site_ids), -1)
        centre = heights[:, :, heights.shape[-1] // 2]
        miss = (hs.data.distances < 0).view_as(heights)[:, :, heights.shape[-1] // 2]
        air = contact.data.current_air_time
        assert air is not None
        near = (air > 0.0) & ~miss & ((centre - wheel_radius) < pre_contact_height)
        cost = cost + pre_weight * torch.sum(mis * near.float(), dim=1)
    return speed_gate(env, command_name, v0, v1, gate_on, split_speed=split_speed) * cost


def stance_duty_floor(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    split_speed: float,
    k: float = 0.75,
    floor_min: float = 0.20,
    floor_max: float = 0.40,
    tau: float = 0.5,
    contact_force: float = 10.0,
    v0: float = 0.1,
    v1: float = 0.3,
    min_contact_s: float = 0.0,
) -> torch.Tensor:
    """``min_contact_s`` (default 0 = as before): a wheel counts as grounded
    only once its current contact has lasted this long (contact sensor's
    ``current_contact_time``). With 0, a single substep above
    ``contact_force`` marks the whole policy step as stance, which run
    2026-11-21_13-51-47_stroke exploited: 11 ms touches between 6-9 ms hops
    (bounce share 0.39-0.41 at 4.7-5.5 m/s, stride_diag of model_2100) met
    the floor with ~40 % flight.

    Per-wheel ground-contact fraction held above a floor that falls with
    the legs' share of the command: ``sum_i max(0, floor - d_i)^2``, x the
    legs-share :func:`speed_gate`. Use with a negative weight.

    ``d_i``: exponential moving average (time constant ``tau`` s) of wheel i
    being grounded (force above ``contact_force`` N at a substep of the sensor
    history); starts at 1 (standing on four wheels) and resets to 1 on
    episode reset.

    ``floor = clip(k / v_legs, floor_min, floor_max)``, ``v_legs =
    ||(max(|vx| - split_speed, 0), vy)||``. Why it falls with speed: with the
    wheels rolling, the legs add ``v_sweep = S f / duty`` (stroke S, stride
    rate f), so ``duty = S f / v_sweep``; S f is bounded by the leg (Phase 1
    reached 0.16 m x 4 Hz = 0.64 m/s), so a fixed floor would ask for a
    stroke the leg cannot make at high speed. ``k`` is that bound
    (0.75 m/s ~ 19 cm at 4 Hz). Phase 2 model_1500 at 5 m/s: duty 0.19-0.23,
    no wheel down 42 % of the time (docs/split_vpies_architecture.md §7)."""
    contact: ContactSensor = env.scene[sensor_name]
    fh = contact.data.force_history
    assert fh is not None
    down = (torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > contact_force).float()  # [B, W]
    if min_contact_s > 0.0:
        con = contact.data.current_contact_time
        assert con is not None
        down = down * (con >= min_contact_s).float()
    d = getattr(env, "_xt_duty_mean", None)
    if d is None or d.shape != down.shape:
        d = torch.ones_like(down)
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    d = torch.where(fresh, torch.ones_like(d), d)
    d = d + min(env.step_dt / tau, 1.0) * (down - d)
    env._xt_duty_mean = d
    cmd = env.command_manager.get_command(command_name)
    leg_vx = torch.clamp(cmd[:, 0].abs() - split_speed, min=0.0)
    v_legs = torch.sqrt(leg_vx * leg_vx + cmd[:, 1] * cmd[:, 1])
    floor = torch.clamp(k / torch.clamp(v_legs, min=1.0e-3), min=floor_min, max=floor_max)
    deficit = torch.clamp(floor.unsqueeze(1) - d, min=0.0)
    gate = speed_gate(env, command_name, v0, v1, "legs", split_speed=split_speed)
    return gate * torch.square(deficit).sum(dim=1)


def leg_negative_power(
    env: "ManagerBasedRlEnv",
    command_name: str,
    split_speed: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    max_power: float = 200.0,
    v0: float = 0.1,
    v1: float = 0.3,
) -> torch.Tensor:
    """Braking (negative) mechanical power of the selected joints [W]:
    ``sum_j min(max(-tau_j qd_j, 0), max_power)``, x the legs-share
    :func:`speed_gate` (0 while the wheels carry the robot and when the
    command drops, so ordinary slowing down is free). Use with a negative
    weight.

    Prices torque spent stopping the legs: the swinging parts (thigh + calf +
    wheel, 2.76 kg per leg, 11 kg in all, about half the robot) must be
    stopped and reversed every stride, and a back-driven calf past its
    no-load speed can only brake. Pushes toward a lower cadence, a smaller
    swing, and limb timing that passes swing energy through the body (Tao,
    Jin et al., arXiv 2609.13290, 2026: their power term charges negative
    power 5x more steeply than positive). ``max_power`` clips each joint so a
    landing spike cannot dominate the term."""
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    w = asset.data.joint_vel[:, asset_cfg.joint_ids]
    neg = torch.clamp(-tau * w, min=0.0, max=max_power).sum(dim=1)
    return speed_gate(env, command_name, v0, v1, "legs", split_speed=split_speed) * neg


def stance_stroke(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    site_cfg: SceneEntityCfg,
    s_max: float = 2.0,
    contact_force: float = 10.0,
    min_contact_s: float = 0.0,
    v0: float = 0.1,
    v1: float = 0.3,
    gate_on: str = "vx",
    split_speed: float = 0.0,
) -> torch.Tensor:
    """The legs' stroke: how fast each grounded wheel's axle is swept back
    under the trunk, ``s_i = (v_base - v_axle_i) . f`` along the heading,
    summed over grounded wheels, clipped per wheel at ``s_max``, normalised so
    two grounded wheels at ``s_max`` give 1, clamped to [-1, 1], x
    :func:`speed_gate`. With the wheel rolling, ``v_base = omega R + s``: the
    stroke is exactly the speed the legs add on top of the wheels.

    SIGNED: a grounded wheel swept forward costs what one swept back pays, so
    a leg that oscillates in contact earns nothing; only "back on the ground,
    forward in the air" pays. Ported from branch rith-run (``stance_stroke``),
    plus the gate options and ``min_contact_s`` (a wheel counts as grounded
    once its contact has lasted that long, so bouncing touches earn nothing).

    Why: run 2026-11-21_13-51-47_stroke, model_2100 (stride_diag, 4.7 m/s
    dash): thigh +2.40 m/s but knee -0.88 m/s in stance, the axle moving only
    2.4 cm from touchdown to lift-off; stroke 1.32 m/s against Phase 2's
    ~2.09. Nothing paid the stroke itself."""
    asset: Entity = env.scene[site_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    heading = asset.data.heading_w
    f = torch.stack((torch.cos(heading), torch.sin(heading)), dim=-1)
    v_base = torch.sum(asset.data.root_link_lin_vel_w[:, :2] * f, dim=-1)
    v_axle = torch.sum(asset.data.site_lin_vel_w[:, site_cfg.site_ids, :2] * f.unsqueeze(1), dim=-1)
    s = torch.clamp(v_base.unsqueeze(1) - v_axle, min=-s_max, max=s_max) / s_max
    fh = contact.data.force_history
    assert fh is not None
    down = torch.max(torch.norm(fh, dim=-1), dim=-1)[0] > contact_force
    if min_contact_s > 0.0:
        con = contact.data.current_contact_time
        assert con is not None
        down = down & (con >= min_contact_s)
    r = torch.clamp(torch.sum(s * down.float(), dim=1) / 2.0, min=-1.0, max=1.0)
    return r * speed_gate(env, command_name, v0, v1, gate_on, split_speed=split_speed)


def wheel_bounce(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    max_air: float = 0.04,
    v0: float = 0.1,
    v1: float = 0.3,
    gate_on: str = "vx",
    split_speed: float = 0.0,
) -> torch.Tensor:
    """Bounces [count per step]: wheels landing this step after an air run
    shorter than ``max_air`` s (a re-touch right after lift-off, not a
    stride), x :func:`speed_gate`. Use with a negative weight. Same 40 ms
    definition as ``scripts/_stability.py`` (BOUNCE_AIR_S), which
    ``stride_diag`` reports as the bounce share.

    Why: run 2026-11-21_13-51-47_stroke, model_2100: bounce share 0.41 at a
    4.7 m/s dash (11 ms contacts, 9 ms air): the wheels chattered to count as
    stance for the duty floor."""
    contact: ContactSensor = env.scene[sensor_name]
    last_air = contact.data.last_air_time
    assert last_air is not None
    landed = contact.compute_first_contact(env.step_dt)
    bounced = landed & (last_air > 0.0) & (last_air < max_air)
    gate = speed_gate(env, command_name, v0, v1, gate_on, split_speed=split_speed)
    return gate * bounced.float().sum(dim=1)


def stance_sweep(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    site_cfg: SceneEntityCfg,
    hip_cfg: SceneEntityCfg,
    wheel_body_cfg: SceneEntityCfg,
    window_center: tuple[float, ...],
    window_half: float | tuple[float, ...] = 0.08,
    min_stroke: float = 0.03,
    contact_force: float = 10.0,
    max_slip: float | None = None,
    wheel_radius: float = 0.086,
    v0: float = 0.1,
    v1: float = 0.3,
    gate_on: str = "vx",
    split_speed: float = 0.0,
    rolling_resistance: float = 0.0,
) -> torch.Tensor:
    """Stroke length paid once per stance, at lift-off [m/s: paid metres per
    second, summed over wheels / 4]. Use with a positive weight.

    Per wheel, ``x`` is the axle's position ahead of its hip (thigh link
    origin) along the direction of the commanded run (heading x sign of the
    vx command), clipped to the window ``center +- window_half``. Every policy
    step the stance accumulates ``(x_prev - x_now) * c * g``:
      - ``c``: the fraction of the step's physics substeps with the wheel's
        contact force above ``contact_force`` (the sensor's per-substep
        history), so a tap or a hop between substeps counts only for the time
        it was down;
      - ``g = clip(1 - slip / max_slip, 0, 1)`` (contact-point slip speed,
        ``v_axle + omega x r``), or 1 with ``max_slip`` None (default). Off
        in the sweep stage: driving the Exp A policy (run
        2026-11-21_13-51-47_stroke, model_2100) at 4.5 m/s, a 0.2 m/s gate
        cut the mean paid stroke from 8.6 to 0.9 cm per stance (wheels near
        their limit slip more than that most of the time; the same gate made
        ``stance_thigh_power`` inert). A wheel kicked back into a slide still
        pushes the trunk through friction; ``wheel_contact_slip`` prices it.
    Signed, so a knee folding against the thigh in stance takes back what the
    thigh swept. The stance ends on the first step with no substep in contact;
    it then pays ``clip(S - min_stroke, 0, 2 window_half - min_stroke)`` if its
    horizontal ground impulse on the wheel along the run, ``sum -F . f
    dt_physics`` over the contact substeps (the sensor's F is the wheel's push
    on the ground), is >= 0, else 0 (a stance that braked on net pays
    nothing, wherever the wheel was placed). x :func:`speed_gate` at lift-off.

    ``rolling_resistance`` (m, default 0 = as before): the wheel geom's
    rolling-friction length. The braking check then adds back
    ``rolling_resistance / wheel_radius x Fn`` per contact substep, the most
    the rolling friction can take, so only braking the policy controls (motor
    torque, slip, a late touchdown) withholds the pay. Rolling drag averages
    ``0.116 x m g`` whatever the gait (the wheels' vertical impulse is the
    weight), so it cannot be avoided, only moved. Exp A model_2100 at 4.5 m/s:
    rear stances lost 0.81-0.89 N s in their first 20 ms with the wheel motor
    pushing (+2.2 N m) at a 404 N landing load; DHAV-1W geoms carry 0.01 m.
    Measured on A3 model_800 / Phase 2 model_1500 at 4.5 m/s: stances failing
    the check 32-58 % raw, 0-3 % with the correction.

    Why the window: a stroke can be lengthened by planting the wheel far
    ahead of the hip. With a rolling wheel that does not brake by itself (the
    ground force is the wheel torque / R), but it costs thigh holding torque,
    invites a late, still-swinging touchdown and closes the same-side wheel
    gap. Past ``center + window_half`` (or behind ``center - window_half``)
    the motion is not paid. ``window_half`` may be one value per wheel (FL FR
    RL RR); each wheel's pay is then capped at its own ``2 half - min_stroke``.

    Why: the duty floor of runs 2026-11-21_13-51-47_stroke and
    2026-11-22_17-09-08_stroke2 forced ground time and was met by chatter;
    ``stance_stroke`` (a per-step stroke rate) paid ~1/160 of tracking and
    moved nothing. This pays the leg's contribution to speed, stride rate x
    stroke length, bounded per stance."""
    asset: Entity = env.scene[site_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    fh = contact.data.force_history
    assert fh is not None, "stance_sweep: contact sensor needs force_history (history_length >= decimation)"
    cmd = env.command_manager.get_command(command_name)
    heading = asset.data.heading_w
    sgn = torch.where(cmd[:, 0] < 0.0, -1.0, 1.0)
    f = torch.stack((torch.cos(heading), torch.sin(heading)), dim=-1) * sgn.unsqueeze(1)  # [B, 2]

    p_axle = asset.data.site_pos_w[:, site_cfg.site_ids, :2]
    p_hip = asset.data.body_link_pos_w[:, hip_cfg.body_ids, :2]
    x = torch.sum((p_axle - p_hip) * f.unsqueeze(1), dim=-1)  # [B, W]
    center = torch.tensor(window_center, device=x.device, dtype=x.dtype)
    half = torch.as_tensor(window_half, device=x.device, dtype=x.dtype).expand_as(center)
    x = torch.clamp(x, min=center - half, max=center + half)

    down_sub = torch.norm(fh, dim=-1) > contact_force  # [B, W, H]
    c = down_sub.float().mean(dim=-1)  # [B, W]
    # The sensor's net force is the wheel's push on the ground (Fz < 0 when
    # standing), so the ground's force on the wheel along the run is -F . f.
    f_run = -(fh[..., 0] * f[:, None, None, 0] + fh[..., 1] * f[:, None, None, 1])  # [B, W, H]
    if rolling_resistance > 0.0:
        f_run = f_run + (rolling_resistance / wheel_radius) * torch.clamp(-fh[..., 2], min=0.0)
    impulse = torch.sum(f_run * down_sub.float(), dim=-1) * env.physics_dt  # [B, W]

    if max_slip is None:
        g = torch.ones_like(x)
    else:
        v = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :]
        w = asset.data.body_link_ang_vel_w[:, wheel_body_cfg.body_ids, :]
        sx = v[..., 0] - wheel_radius * w[..., 1]
        sy = v[..., 1] + wheel_radius * w[..., 0]
        g = torch.clamp(1.0 - torch.sqrt(sx * sx + sy * sy) / max_slip, min=0.0, max=1.0)

    st = getattr(env, "_xt_sweep_state", None)
    if st is None or st["x"].shape != x.shape:
        st = {"x": x.clone(), "s": torch.zeros_like(x), "j": torch.zeros_like(x), "on": torch.zeros_like(x, dtype=torch.bool)}
        env._xt_sweep_state = st
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    x_prev = torch.where(fresh, x, st["x"])
    s = torch.where(fresh, torch.zeros_like(x), st["s"])
    j = torch.where(fresh, torch.zeros_like(x), st["j"])
    on = st["on"] & ~fresh

    touching = c > 0.0
    s = s + (x_prev - x) * c * g * touching.float()
    j = j + impulse
    ended = on & ~touching
    paid = torch.clamp(s - min_stroke, min=torch.zeros_like(s), max=2.0 * half - min_stroke)
    paid = paid * (j >= 0.0).float() * ended.float()

    # A wheel that is not in stance carries nothing over to its next stance.
    st["x"] = x
    st["s"] = torch.where(touching, s, torch.zeros_like(s))
    st["j"] = torch.where(touching, j, torch.zeros_like(j))
    st["on"] = touching

    gate = speed_gate(env, command_name, v0, v1, gate_on, split_speed=split_speed)
    return gate * paid.sum(dim=1) / (4.0 * env.step_dt)


def launch_speed_deficit(
    env: "ManagerBasedRlEnv",
    command_name: str,
    window_s: float = 2.0,
    min_jump: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Forward speed short of the command right after a speed-up [m/s]:
    ``max(0, |cmd_x| - sign(cmd_x) v_x)`` (base frame), only while the
    command is younger than ``window_s`` s and only in segments that began at
    least ``min_jump`` m/s below the command. Use with a negative weight.

    One-sided (overshoot is ``command_overspeed``'s; slowing down for a lower
    command is free) and capped by the error, so there is nothing to farm.
    A segment starts when the command term's ``time_since_resample`` drops
    (resample or reset); its start speed is recorded then.

    Why: the exp tracking kernel (std 0.3 |cmd|) is flat at launch errors:
    at a 4.5 m/s command, 1 m/s more speed is worth 0.0007 at a 4 m/s error
    and 0.024 at 3 m/s, plus 0.06 from the linear term, while smoothness and
    torque penalties price every hard push. A3 model_800 from standing at
    4.5 m/s: 2.73 m/s at 1 s, 3.90 at 2 s, with 1.3-1.7 wheels down and
    2.9-3.5 N m of wheel torque against a 4.7-11.5 N m motor limit."""
    asset: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    t = term.time_since_resample
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    sgn = torch.where(cmd_x < 0.0, -1.0, 1.0)
    v = asset.data.root_link_lin_vel_b[:, 0] * sgn
    st = getattr(env, "_xt_launch_state", None)
    if st is None or st["t"].shape != t.shape:
        st = {"t": torch.full_like(t, float("inf")), "jump": torch.zeros_like(t)}
        env._xt_launch_state = st
    new = (t < st["t"]) | (env.episode_length_buf <= 1)
    st["jump"] = torch.where(new, cmd_x.abs() - v, st["jump"])
    st["t"] = t.clone()
    active = (t < window_s) & (st["jump"] >= min_jump)
    return torch.clamp(cmd_x.abs() - v, min=0.0) * active.float()


def joint_upper_stop(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    margin: float = 0.03,
) -> torch.Tensor:
    """Joints pressed toward their upper (hard) limit [-]: ``sum_j
    (max(0, q_j - (q_max_j - margin)) / margin)^2``: 0 until ``margin`` rad
    short of the stop, 1 at the stop, 4 at ``margin`` past it. Quadratic, so
    its gradient is 0 where it starts. Use with a negative weight.

    For the calves the upper limit is the extension stop (-0.86 rad), where a
    straight leg rests on the joint limit: in MuJoCo a soft constraint takes
    the load for free, on hardware a hard stop does. ``joint_pos_limits``
    (-1 per rad past 90 % of the range) barely prices it: A4 model_300 at a
    5.5 m/s dash had a rear calf past the stop 34 % of the time, up to
    0.077 rad deep, and paid ~0.04/s for it."""
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    q_max = asset.data.joint_pos_limits[:, asset_cfg.joint_ids, 1]
    over = torch.clamp(q - (q_max - margin), min=0.0) / margin
    return torch.sum(over * over, dim=1)


def swing_negative_work(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    contact_force: float = 10.0,
    max_power: float = 500.0,
) -> torch.Tensor:
    """Braking (negative) mechanical power of the leg joints of legs in the
    air [W]: ``sum_legs sum_joints max(0, -tau * omega) * swinging``. Use with
    a negative weight.

    ``asset_cfg`` names two joints per leg, legs in the contact sensor's order
    (FL FR RL RR), e.g. ``(FL_thigh, FL_calf, FR_thigh, FR_calf, ...)``. A leg
    is swinging when none of the step's physics substeps had its wheel above
    ``contact_force``. Stance is not priced: absorbing a landing or braking the
    body stays free. ``max_power`` bounds each joint's term (a back-driven
    joint can briefly exceed any physical figure).

    Why: A4 model_300 (MuJoCo, 5.7 m/s command, 5.38 actual) in the swing puts
    +46-50 W per leg into the knee while the thigh absorbs -47 W (front) and
    -29 W (rear): the knee's fold throws the leg forward and the thigh brakes
    it. Pricing the braking leaves two cheap answers, a softer knee fold or a
    thigh-driven swing, the thigh being the joint with spare speed (27-43 % of
    no-load at the 95th percentile, vs 85-100 % for the knee)."""
    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    fh = contact.data.force_history
    assert fh is not None, "swing_negative_work: contact sensor needs force_history"
    swinging = ~torch.any(torch.norm(fh, dim=-1) > contact_force, dim=-1)  # [B, W]
    tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    omega = asset.data.joint_vel[:, asset_cfg.joint_ids]
    neg = torch.clamp(-tau * omega, min=0.0, max=max_power)  # [B, 2W]
    B, W = swinging.shape
    per_leg = neg.view(B, W, -1).sum(dim=-1)
    return torch.sum(per_leg * swinging.float(), dim=1)


# --------------------------------------------------------------------------- #
# Exp A8 "landing": front-leg touchdown, knee timing and their guards
# --------------------------------------------------------------------------- #
# Measured on A7 model_200 and s77 (rith-run Robust3 final) in MuJoCo at a 6.0
# m/s command (2 kHz), see each docstring. Every term below is a penalty
# (weight < 0): nothing can be farmed, a policy can only avoid the priced
# situation. They read the simulator state for the REWARD only; none of it
# reaches the actor's observation.


def _forward_speed_gate(env: "ManagerBasedRlEnv", command_name: str, v0: float, v1: float) -> torch.Tensor:
    """:func:`speed_gate` on |vx|, and 0 for a backward command: the A8 terms
    describe a forward run (thigh "forward" swing, wheel "ahead" of the hip)."""
    cmd = env.command_manager.get_command(command_name)
    return speed_gate(env, command_name, v0, v1) * (cmd[:, 0] > 0.0).float()


def _previous_step_value(env: "ManagerBasedRlEnv", key: str, value: torch.Tensor) -> torch.Tensor:
    """The value of ``value`` one policy step ago (the current value on an
    episode's first step), kept on the env under ``key``. Call once per step
    per key: the reward manager evaluates each term once per step."""
    prev = getattr(env, key, None)
    if prev is None or prev.shape != value.shape:
        prev = value.clone()
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    out = torch.where(fresh, value, prev)
    setattr(env, key, value.clone())
    return out


def _loaded_touchdown(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    wheel_ids: tuple[int, ...],
    contact_force: float,
    key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(event, t_since)``, each ``[B, n]`` for the wheels ``wheel_ids``:
    ``event`` on the first policy step of a LOADED stance (some physics
    substep above ``contact_force``, after a step with none), ``t_since`` the
    time from the oldest loaded substep of this step to now [s]. State kept on
    the env under ``key`` (one key per calling term).

    Not the sensor's ``compute_first_contact``: its air-time clock counts any
    contact (``found > 0``), so a light kiss of the rim at full reach, before
    the loaded landing, is a "touchdown" there. A7 model_200 at 6.0 m/s in the
    training env: its first contacts land +2.8 cm ahead on average but +9.4 cm
    at the 90th percentile, while its loaded (> 10 N) touchdowns in MuJoCo
    stay within +4.8 cm."""
    contact: ContactSensor = env.scene[sensor_name]
    fh = contact.data.force_history
    assert fh is not None, "_loaded_touchdown: contact sensor needs force_history"
    down = torch.norm(fh[:, list(wheel_ids)], dim=-1) > contact_force  # [B, n, H], index 0 = newest
    touching = down.any(dim=-1)
    prev = getattr(env, key, None)
    if prev is None or prev.shape != touching.shape:
        prev = torch.zeros_like(touching)
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    event = touching & ~prev & ~fresh
    setattr(env, key, touching.clone())
    h = down.shape[-1]
    idx = torch.arange(h, device=down.device).expand_as(down)
    oldest = torch.max(torch.where(down, idx, torch.zeros_like(idx)), dim=-1).values  # [B, n]
    t_since = (oldest.float() + 0.5) * env.physics_dt
    return event, t_since


def front_stance_braking(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_name: str = "robot",
    wheel_ids: tuple[int, ...] = (0, 1),
    contact_force: float = 10.0,
    min_vertical_impulse: float = 2.0,
    max_ratio: float = 0.5,
    v0: float = 3.0,
    v1: float = 4.0,
) -> torch.Tensor:
    """Net braking of each stance of the wheels ``wheel_ids`` (contact-sensor
    columns, FL FR RL RR = 0 1 2 3), counted once at lift-off:
    ``clamp(relu(-Jx) / max(Jz, min_vertical_impulse), 0, max_ratio)``, with
    ``Jx`` the ground's horizontal impulse on the wheel along the heading and
    ``Jz`` its vertical impulse over the stance, both summed over the physics
    substeps of the sensor's ``force_history`` (needs history_length >=
    decimation). Summed over the wheels, x :func:`_forward_speed_gate` at
    lift-off, / step_dt so each stance counts ``weight x ratio``. Use with a
    negative weight.

    Raw impulse, no rolling-resistance add-back (unlike the brake check of
    :func:`stance_sweep`): with it every stance of both policies below reads
    "not braking", so the term would be inert. A7 model_200 (6.0 m/s): front
    stances brake on net 97 % of the time, mean ratio 0.046, nearly all of it
    (-0.27 of -0.27 N s) in the first 10 ms, and nothing is pushed back later
    in the stance. s77: the first 10 ms brake harder (-0.41 N s), the rest of
    the same stance pushes +0.38, mean ratio 0.002. Charging only the NET
    braking of a stance prices landing off ground speed and not pushing back
    within the stance, whatever does the pushing (thigh sweep, wheel torque).

    Normalised by the stance's own vertical impulse, so unloading the front
    wheels does not lower it; the floor ``min_vertical_impulse`` (a normal
    stance carries ~11 N s) keeps a brief tap from dividing by ~0."""
    asset: Entity = env.scene[asset_name]
    contact: ContactSensor = env.scene[sensor_name]
    fh = contact.data.force_history
    assert fh is not None, "front_stance_braking: contact sensor needs force_history"
    fh = fh[:, list(wheel_ids)]  # [B, n, H, 3]: the push of the wheel on the ground
    heading = asset.data.heading_w
    f = torch.stack((torch.cos(heading), torch.sin(heading)), dim=-1)  # [B, 2]
    down = torch.norm(fh, dim=-1) > contact_force  # [B, n, H]
    f_run = -(fh[..., 0] * f[:, None, None, 0] + fh[..., 1] * f[:, None, None, 1])
    f_up = torch.clamp(-fh[..., 2], min=0.0)
    jx_step = torch.sum(f_run * down.float(), dim=-1) * env.physics_dt  # [B, n]
    jz_step = torch.sum(f_up * down.float(), dim=-1) * env.physics_dt
    touching = down.any(dim=-1)

    st = getattr(env, "_xt_front_brake_state", None)
    if st is None or st["jx"].shape != jx_step.shape:
        st = {"jx": torch.zeros_like(jx_step), "jz": torch.zeros_like(jz_step),
              "on": torch.zeros_like(touching)}
        env._xt_front_brake_state = st
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    jx = torch.where(fresh, torch.zeros_like(jx_step), st["jx"]) + jx_step
    jz = torch.where(fresh, torch.zeros_like(jz_step), st["jz"]) + jz_step
    ended = st["on"] & ~fresh & ~touching
    ratio = torch.clamp(torch.clamp(-jx, min=0.0) / torch.clamp(jz, min=min_vertical_impulse), max=max_ratio)
    paid = ratio * ended.float()
    st["jx"] = torch.where(touching, jx, torch.zeros_like(jx))
    st["jz"] = torch.where(touching, jz, torch.zeros_like(jz))
    st["on"] = touching
    return paid.sum(dim=1) * _forward_speed_gate(env, command_name, v0, v1) / env.step_dt


def motor_operating_region(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    max_excess: float = 1.0,
) -> torch.Tensor:
    """PD torque DEMAND outside the torque-speed region of each actuator (the
    region :func:`mjlab.actuator.dc_actuator.dc_motor_clip` delivers): per
    joint ``(excess / saturation_effort)^2``, excess clamped at ``max_excess``
    x saturation, summed over the ``asset_cfg`` joints. 0 anywhere inside the
    region. Use with a negative weight.

    Port of the rith-run term (the motor-operating-region constraint of Shin
    et al., arXiv 2312.17507, 2023, as a penalty). A demand outside the region
    is clipped silently, so the leg does not do what the policy planned
    exactly when it is fastest. A7 model_200 at 6.0 m/s has the calves on
    their torque-speed limit 38 % of the time. The region is the linear curve
    of the simulator, below the measured leg curve of xTerra at speed, so this
    errs on the safe side. Actuators without ``saturation_effort`` are
    skipped."""
    asset: Entity = env.scene[asset_cfg.name]
    n = asset.data.joint_pos.shape[1]
    sel = torch.zeros(n, dtype=torch.bool, device=env.device)
    sel[asset_cfg.joint_ids] = True
    total = torch.zeros(env.num_envs, device=env.device)
    for a in asset.actuators:
        if getattr(a, "saturation_effort", None) is None:
            continue
        ids = a.target_ids
        keep = sel[ids]
        if not bool(keep.any()):
            continue
        q = asset.data.joint_pos[:, ids]
        qd = asset.data.joint_vel[:, ids]
        tau = a.stiffness * (asset.data.joint_pos_target[:, ids] - q)
        tau = tau + a.damping * (asset.data.joint_vel_target[:, ids] - qd)
        tau = tau + asset.data.joint_effort_target[:, ids]
        sat, vnl, lim = a.saturation_effort, a.velocity_limit_motor, a.force_limit
        v = torch.clamp(qd, min=-vnl * (1.0 + lim / sat), max=vnl * (1.0 + lim / sat))
        top = torch.clamp(sat * (1.0 - v / vnl), max=lim)
        bottom = torch.clamp(sat * (-1.0 - v / vnl), min=-lim)
        excess = torch.clamp(tau - top, min=0.0) + torch.clamp(bottom - tau, min=0.0)
        excess = torch.clamp(excess / sat, max=max_excess)
        total = total + torch.sum(torch.square(excess) * keep.float(), dim=1)
    return total


def wheel_clearance(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    wheel_radius: float = 0.086,
    margin: float = 0.06,
) -> torch.Tensor:
    """``sum over wheel pairs relu(2 r + margin - d)`` [m], ``d`` the distance
    between two wheel centres (``asset_cfg.body_ids``: the four wheels). 0
    while every pair of rims is more than ``margin`` apart. Speed-independent.
    Use with a negative weight.

    Port of the rith-run term (same-side wheels touched in their evals once 20
    ms of action latency was added; ``self_collision`` only charges the
    contact itself). A guard: the closest pair of A7 model_200 is FL-RL at
    29.7 cm (s77: 31.9 cm at 7.7 m/s), against 2 r + 6 cm = 23.2 cm."""
    asset: Entity = env.scene[asset_cfg.name]
    p = asset.data.body_link_pos_w[:, asset_cfg.body_ids]  # [B, 4, 3]
    d = torch.cdist(p, p)
    lim = 2.0 * wheel_radius + margin
    iu = torch.triu_indices(p.shape[1], p.shape[1], offset=1, device=p.device)
    return torch.sum(torch.clamp(lim - d[:, iu[0], iu[1]], min=0.0), dim=1)


def joint_default_offset_excess(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    upper: float | None = None,
    lower: float | None = None,
    scale: float = 0.1,
    command_name: str | None = None,
    v0: float = 0.0,
    v1: float = 0.0,
) -> torch.Tensor:
    """Joints outside a band around their DEFAULT angle [-]: with
    ``d = q - q_default``, ``sum_j ((relu(d - upper) + relu(lower - d)) /
    scale)^2`` (a None side is open). Quadratic, so its gradient is 0 where it
    starts. Optional :func:`_forward_speed_gate` with ``command_name``. Use
    with a negative weight.

    Used twice in A8:
      - front thighs, ``upper`` +25 deg: the closest self pair in every eval is
        the front knee and the trunk (``calf_collision1 | trunk_collision``),
        and that gap depends on the BACKWARD angle of the front thigh alone
        (posed model: 14.3 cm at default, 8.6 at +20 deg, ~7 at +25, 5.5 at
        +30, 3.7 at +40; the knee angle moves it < 1.5 cm). A7 model_200
        reaches +20.8 deg (8.3 cm in the eval), s77 +32 deg (4.8 cm at 7.7
        m/s). A joint band, not a geometric distance, on purpose: a distance
        guard could be met by splaying the knees out sideways, a thigh angle
        cannot.
      - front calves, ``lower`` -35 deg (speed-gated): the knee-timing term
        favours keeping the knee folded through the forward swing; this caps
        how deep (A7 folds to -18 deg in the swing, s77 -26 at 6.0 and -34 at
        7.7), so the unfold still fits before touchdown."""
    asset: Entity = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    d = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
    over = torch.zeros_like(d)
    if upper is not None:
        over = over + torch.clamp(d - upper, min=0.0)
    if lower is not None:
        over = over + torch.clamp(lower - d, min=0.0)
    r = torch.sum(torch.square(over / scale), dim=1)
    if command_name is not None:
        r = r * _forward_speed_gate(env, command_name, v0, v1)
    return r


def front_touchdown_ahead(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    site_cfg: SceneEntityCfg,
    wheel_ids: tuple[int, ...] = (0, 1),
    x_max: float = 0.10,
    x_scale: float = 0.05,
    max_excess: float = 2.0,
    contact_force: float = 10.0,
    v0: float = 3.0,
    v1: float = 4.0,
) -> torch.Tensor:
    """Per loaded touchdown of the wheels ``wheel_ids``
    (:func:`_loaded_touchdown`): how far the axle lands ahead of its hip
    (thigh link origin) along the heading beyond ``x_max``, in units of
    ``x_scale``, clamped at ``max_excess``; summed, x
    :func:`_forward_speed_gate`, / step_dt so each touchdown counts ``weight x
    excess``. Use with a negative weight.

    The touchdown is seen at the end of the policy step, after the stance has
    swept the axle back at ``v_base - v_axle`` since the first loaded substep;
    the position is moved back to that instant with ``x + (v_base - v_axle) x
    t_since`` (the correction of the rith-run term, timed by substep).

    A guard against over-reaching once A8 prices braking. A7 model_200 at 6.0
    m/s lands its front axles +7.0 cm ahead in the training env (p90 9.3, max
    10.8; velocity correction and interpolation between the policy steps agree
    within 0.2 cm) and +3.6 (max 4.8) in the MuJoCo eval (different contact
    model); s77 in the MuJoCo eval +7.7 at 6.0, +4.9 at 7.7. The rith-run
    notes: landing 7.5 cm ahead (MuJoCo eval) pitched their robot nose-up and
    turned the front leg against its sweep. ``asset_cfg.body_ids``: the thigh
    links, ``site_cfg.site_ids``: the axle sites of the SAME legs as
    ``wheel_ids``, in the same order."""
    asset: Entity = env.scene[asset_cfg.name]
    event, t_since = _loaded_touchdown(env, sensor_name, wheel_ids, contact_force, "_xt_td_ahead_on")
    heading = asset.data.heading_w
    f = torch.stack((torch.cos(heading), torch.sin(heading)), dim=-1)  # [B, 2]
    hip = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :2]
    axle = asset.data.site_pos_w[:, site_cfg.site_ids, :2]
    x = torch.sum((axle - hip) * f.unsqueeze(1), dim=-1)  # [B, n]
    v_base = torch.sum(asset.data.root_link_lin_vel_w[:, :2] * f, dim=-1)
    v_axle = torch.sum(asset.data.site_lin_vel_w[:, site_cfg.site_ids, :2] * f.unsqueeze(1), dim=-1)
    x_td = x + (v_base.unsqueeze(1) - v_axle) * t_since
    exc = torch.clamp((x_td - x_max) / max(x_scale, 1e-6), min=0.0, max=max_excess)
    return torch.sum(exc * event.float(), dim=1) * _forward_speed_gate(env, command_name, v0, v1) / env.step_dt


def front_swing_knee_overlap(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    wheel_ids: tuple[int, ...] = (0, 1),
    contact_force: float = 10.0,
    max_power: float = 500.0,
    v0: float = 3.0,
    v1: float = 4.0,
) -> torch.Tensor:
    """Knee straightening while the thigh brakes the forward swing of the leg
    [W]: per leg in the air (no substep of the step above ``contact_force``),
    when the thigh swings forward (``w_thigh < 0``) and brakes (``tau w < 0``)
    while the knee straightens (``w_calf > 0``) and drives (``tau w > 0``),
    ``min(P_calf, -P_thigh)``, each clamped at ``max_power``; summed over the
    legs, x :func:`_forward_speed_gate`. Use with a negative weight.

    The energy the knee throws into the leg that the thigh takes back out:
    straightening the knee during the forward swing flings the wheel forward
    and makes the leg 46 % heavier to stop (thigh-axis inertia 0.182 vs 0.125
    kg m^2 folded), so the thigh brakes on its limit and reverses late. A7
    model_200 at 6.0 m/s: 12 W per front leg (2 kHz; 15 W as a 50 Hz policy
    samples it), s77 4 W (2.0 at 7.7). Rear legs read alike in both (~10 W),
    so only the front legs are priced. The EARLY swing, where the knee folds
    while the thigh stops the backward swing (``w_thigh > 0``), is not priced:
    s77 does more of it than A7 and it lifts the wheel clear.

    Guards for the ways around it: :func:`front_touchdown_thigh_forward`
    (thigh stops braking and lands still swinging forward),
    :func:`front_touchdown_knee_bend` (knee extends on the ground instead),
    :func:`front_swing_floor` (knee extends early, the wheel drags),
    :func:`joint_default_offset_excess` on the calves (fold too deep).
    ``asset_cfg.joint_ids``: (thigh, calf) per leg, legs in ``wheel_ids``
    order (``preserve_order``)."""
    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    fh = contact.data.force_history
    assert fh is not None, "front_swing_knee_overlap: contact sensor needs force_history"
    swinging = ~torch.any(torch.norm(fh[:, list(wheel_ids)], dim=-1) > contact_force, dim=-1)  # [B, n]
    jids = asset_cfg.joint_ids
    w = asset.data.joint_vel[:, jids].view(env.num_envs, len(wheel_ids), 2)
    p = asset.data.qfrc_actuator[:, jids].view(env.num_envs, len(wheel_ids), 2) * w
    w_th, w_ca, p_th, p_ca = w[..., 0], w[..., 1], p[..., 0], p[..., 1]
    m = swinging & (w_th < 0.0) & (p_th < 0.0) & (w_ca > 0.0) & (p_ca > 0.0)
    overlap = torch.minimum(torch.clamp(p_ca, 0.0, max_power), torch.clamp(-p_th, 0.0, max_power))
    return torch.sum(overlap * m.float(), dim=1) * _forward_speed_gate(env, command_name, v0, v1)


def front_touchdown_thigh_forward(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    wheel_ids: tuple[int, ...] = (0, 1),
    min_speed: float = 0.0,
    speed_scale: float = 2.0,
    max_excess: float = 2.0,
    contact_force: float = 10.0,
    v0: float = 3.0,
    v1: float = 4.0,
) -> torch.Tensor:
    """Per loaded touchdown of the wheels ``wheel_ids``
    (:func:`_loaded_touchdown`): the thigh still swinging the leg FORWARD one
    policy step before the touchdown was seen,
    ``clamp((min_speed - w_thigh_prev) / speed_scale, 0, max_excess)``; summed,
    x :func:`_forward_speed_gate`, / step_dt. Use with a negative weight.

    Guard for :func:`front_swing_knee_overlap`: the cheapest way around it is a
    thigh that stops braking, so the leg overswings and lands while still
    moving forward (a braking impact, nose-up). A wheel should land with its
    leg already swinging back: A7 model_200 at 6.0 m/s, 10 ms before
    touchdown, +3.1 rad/s (min +2.5; +1.6 at 4.5), s77 +5.2 (+6.6 at 7.7), so
    it reads 0 on both. ``asset_cfg.joint_ids``: the thighs of ``wheel_ids``."""
    asset: Entity = env.scene[asset_cfg.name]
    w_prev = _previous_step_value(env, "_xt_prev_front_thigh_vel", asset.data.joint_vel[:, asset_cfg.joint_ids])
    event, _ = _loaded_touchdown(env, sensor_name, wheel_ids, contact_force, "_xt_td_thigh_on")
    exc = torch.clamp((min_speed - w_prev) / max(speed_scale, 1e-6), min=0.0, max=max_excess)
    return torch.sum(exc * event.float(), dim=1) * _forward_speed_gate(env, command_name, v0, v1) / env.step_dt


def front_touchdown_knee_bend(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    wheel_ids: tuple[int, ...] = (0, 1),
    max_bend: float = 0.1396,
    bend_scale: float = 0.1,
    max_excess: float = 2.0,
    contact_force: float = 10.0,
    v0: float = 3.0,
    v1: float = 4.0,
) -> torch.Tensor:
    """Per loaded touchdown of the wheels ``wheel_ids``
    (:func:`_loaded_touchdown`): the knee more than
    ``max_bend`` rad (8 deg) more bent than its default one policy step before
    the touchdown was seen, in units of ``bend_scale``, clamped at
    ``max_excess``; summed, x :func:`_forward_speed_gate`, / step_dt. Use with
    a negative weight.

    Guard for :func:`front_swing_knee_overlap`: delaying the knee past the
    swing means landing bent and straightening on the ground, which pushes the
    body up (more flight) and drops it at landing. A7 model_200 lands its
    front knees at +1.6 deg from default (6.0 m/s; +9.6 at 4.5), s77 +14 (6.0)
    and +4.5 (7.7): 0 on both. ``asset_cfg.joint_ids``: the calves of
    ``wheel_ids``."""
    asset: Entity = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    d = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
    d_prev = _previous_step_value(env, "_xt_prev_front_knee_offset", d)
    event, _ = _loaded_touchdown(env, sensor_name, wheel_ids, contact_force, "_xt_td_knee_on")
    exc = torch.clamp((-max_bend - d_prev) / max(bend_scale, 1e-6), min=0.0, max=max_excess)
    return torch.sum(exc * event.float(), dim=1) * _forward_speed_gate(env, command_name, v0, v1) / env.step_dt


def front_swing_floor(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    height_sensor_name: str,
    site_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    wheel_ids: tuple[int, ...] = (0, 1),
    min_height: float = 0.015,
    wheel_radius: float = 0.086,
    contact_force: float = 10.0,
    v0: float = 3.0,
    v1: float = 4.0,
) -> torch.Tensor:
    """Wheel skimming the ground during the forward swing [-]: per leg in the
    air (no substep above ``contact_force``) with its thigh swinging forward,
    ``clamp((min_height - h) / min_height, 0, 1)``, ``h`` the height of the
    rim above the terrain straight below the axle (the centre ray of the
    height sensor, as :func:`swing_clearance`; a missed ray counts as clear);
    summed, x :func:`_forward_speed_gate`. Use with a negative weight.

    Guard for :func:`front_swing_knee_overlap`: straightening the knee early,
    before the thigh brakes, keeps the wheel low through the forward swing (a
    stub or trip). ``swing_clearance`` pays height up to its target but has no
    floor. A7 model_200 at 6.0 m/s: lowest rim in the forward swing 3.1 cm
    (min 2.4), s77 4.8 (6.0) / 6.5 (7.7): 0 on both.
    ``site_cfg.site_ids``: all four axle sites in the frame order of the
    height sensor; ``asset_cfg.joint_ids``: the thighs of ``wheel_ids``."""
    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    fh = contact.data.force_history
    assert fh is not None, "front_swing_floor: contact sensor needs force_history"
    ids = list(wheel_ids)
    swinging = ~torch.any(torch.norm(fh[:, ids], dim=-1) > contact_force, dim=-1)  # [B, n]
    hs = env.scene[height_sensor_name]
    n_sites = len(site_cfg.site_ids)
    heights = hs.data.heights.view(env.num_envs, n_sites, -1)
    mid = heights.shape[-1] // 2
    centre = heights[:, :, mid][:, ids]
    miss = (hs.data.distances < 0).view(env.num_envs, n_sites, -1)[:, :, mid][:, ids]
    lift = centre - wheel_radius
    low = torch.clamp((min_height - lift) / max(min_height, 1e-6), min=0.0, max=1.0)
    fwd = asset.data.joint_vel[:, asset_cfg.joint_ids] < 0.0
    m = swinging & fwd & ~miss
    return torch.sum(low * m.float(), dim=1) * _forward_speed_gate(env, command_name, v0, v1)


# --------------------------------------------------------------------------- #
# Exp A10 "sprint": effort penalties relaxed on sprint commands only
# --------------------------------------------------------------------------- #
def sprint_relaxed(
    env: "ManagerBasedRlEnv",
    relax_func,
    relax_command: str = "twist",
    relax_v_lo: float = 4.5,
    relax_v_hi: float = 5.5,
    relax_scale: float = 0.5,
    **term_params,
) -> torch.Tensor:
    """Another reward term, scaled down on fast forward commands:
    ``relax_func(env, **term_params) x (1 - (1 - relax_scale) x b)``, with
    ``b`` = :func:`_speed_blend` of the forward command (0 at |cmd_x| <=
    ``relax_v_lo``, 1 at >= ``relax_v_hi``). Below ``relax_v_lo`` the term is
    exactly the wrapped one.

    The wrapped term's own parameters stay at the top level of the term's
    ``params`` (so the reward manager resolves its ``SceneEntityCfg``s as
    before); this wrapper's take the ``relax_`` prefix so they never collide
    (e.g. a wrapped ``command_name``). Plain function terms only.

    Why: A7 model_200 at a 6.0 m/s command in the A9 env (5.76 m/s actual)
    pays ~1.2/s of effort penalties (swing braking, torque rate, torques,
    landing force, joint speed reserve) while each extra 0.1 m/s earns only
    ~0.07/s of forward tracking, so pushing harder near top speed loses
    reward. Relaxing them on sprint commands only keeps the low-speed gait,
    where the robot spends most of its time, exactly as trained."""
    assert 0.0 <= relax_scale <= 1.0, relax_scale
    value = relax_func(env, **term_params)
    b = _speed_blend(env, relax_command, relax_v_lo, relax_v_hi)
    return value * (1.0 - (1.0 - relax_scale) * b)


def wheel_retouch(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    wheel_ids: tuple[int, ...] = (0, 1, 2, 3),
    max_air: float = 0.04,
    v0: float = 3.0,
    v1: float = 4.0,
) -> torch.Tensor:
    """Number of the wheels ``wheel_ids`` (contact-sensor order FL FR RL RR)
    landing this step after less than ``max_air`` s in the air [-], x
    :func:`_forward_speed_gate`. Use with a negative weight.

    A lift that short is not a swing (a stride's swing is ~0.2 s at 4 Hz) but
    a bounce off the landing or a chatter inside one stance. In every A6-A10
    MuJoCo eval at 6 m/s each rear wheel touches down twice per stride (a
    ~5 ms re-contact ~10 ms after the main one: 68 rear vs 34 front stances
    in A10 model_200); s77 touches once. The second touch splits the stance,
    so the rear's ground time stops matching its diagonal front's. Only the
    re-landing is charged: a normal landing after a real swing is free, so
    the term cannot be met by shortening the stride."""
    sensor: ContactSensor = env.scene[sensor_name]
    ids = list(wheel_ids)
    last_air = sensor.data.last_air_time
    assert last_air is not None
    landed = sensor.compute_first_contact(env.step_dt)[:, ids]
    air = last_air[:, ids]
    bounce = landed & (air > 0.0) & (air < max_air)
    return bounce.float().sum(dim=1) * _forward_speed_gate(env, command_name, v0, v1)


def diagonal_stance_match(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    pairs: tuple[tuple[int, int], ...] = ((2, 1), (3, 0)),
    tol: float = 0.005,
    max_err: float = 0.05,
    min_stance: float = 0.015,
    v0: float = 3.0,
    v1: float = 4.0,
) -> torch.Tensor:
    """Ground-time mismatch of each diagonal pair [s], paid when the first
    wheel of a pair (the rear: RL with FR, RR with FL) lifts off:
    ``clamp(|T_rear - T_front| - tol, 0, max_err)``, ``T`` the stance time
    just ended (the front's running one if it is still down), x
    :func:`_forward_speed_gate`. Use with a negative weight.

    In a trot the diagonal pair carries the trunk together; a rear wheel left
    down after its front has lifted (or lifted early) leaves one wheel under
    an end of the trunk, which pitches and rolls it. A10 model_200 at 6 m/s:
    rear ground time 1.14x the front's, trunk pitch sd 0.64 deg vs 0.28 in
    A8b model_500. A longer rear stroke must then come from a faster sweep,
    not a longer stance. :func:`trot_gait`'s pair sync (std 0.1 s^2) cannot
    see a 5-10 ms difference. Lift-offs that end a stance shorter than
    ``min_stance`` (a bounce, priced by :func:`wheel_retouch`) are skipped."""
    sensor: ContactSensor = env.scene[sensor_name]
    last_con = sensor.data.last_contact_time
    cur_con = sensor.data.current_contact_time
    assert last_con is not None and cur_con is not None
    lifted = sensor.compute_first_air(env.step_dt)
    out = torch.zeros(env.num_envs, device=env.device)
    for r, f in pairs:
        t_r = last_con[:, r]
        t_f = torch.where(cur_con[:, f] > 0.0, cur_con[:, f], last_con[:, f])
        err = torch.clamp(torch.abs(t_r - t_f) - tol, min=0.0, max=max_err)
        ok = lifted[:, r] & (t_r >= min_stance) & (t_f > 0.0)
        out = out + err * ok.float()
    return out * _forward_speed_gate(env, command_name, v0, v1)


# ---------------------------------------------------------------------------
# Split-VPIES terrain stage (phase2_env_cfg_split_vpies_terrain.py)
# ---------------------------------------------------------------------------


def command_overspeed_avg(
    env: "ManagerBasedRlEnv",
    command_name: str,
    window_s: float = 0.5,
    settle_s: float = 1.0,
    allowance: float = 0.03,
    v0: float = 0.1,
    v1: float = 0.3,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Overshoot of the STRIDE-AVERAGED forward speed past the command [m/s]:
    ``clamp(sign(cmd) * (ema_vx - cmd) - allowance, 0)`` x :func:`speed_gate`.

    The body speed swings inside every stride (sd ~0.34 m/s at 6 m/s), so a
    per-step test needs a wide allowance (``command_overspeed``: 0.1 m/s) and
    still taxes the stride's peaks. An EMA over ``window_s`` (about two
    strides) sees the speed the robot holds, so the allowance can be tight.
    A10 model_200 holds +0.09 m/s at 0.5-1 m/s and +0.14-0.21 at 3-5 m/s in the
    training env. The EMA restarts at every new command (and reset) and the
    first ``settle_s`` of a command is not scored, so braking from a faster
    command is not charged while it happens. State on ``env._xt_ovs_*``."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    alpha = min(float(env.step_dt) / max(float(window_s), 1e-3), 1.0)
    ema = getattr(env, "_xt_ovs_ema", None)
    prev = getattr(env, "_xt_ovs_cmd", None)
    age = getattr(env, "_xt_ovs_age", None)
    if ema is None or ema.shape != vx.shape or prev is None or age is None:
        ema, age = vx.clone(), torch.zeros_like(vx)
    else:
        new_leg = torch.any(cmd != prev, dim=1) | (env.episode_length_buf <= 1)
        ema = torch.where(new_leg, vx, (1.0 - alpha) * ema + alpha * vx)
        age = torch.where(new_leg, torch.zeros_like(age), age + float(env.step_dt))
    env._xt_ovs_ema, env._xt_ovs_cmd, env._xt_ovs_age = ema.detach(), cmd.clone(), age
    cx = cmd[:, 0]
    over = torch.clamp(torch.sign(cx) * (ema - cx) - float(allowance), min=0.0)
    settled = (age >= float(settle_s)).float()
    return speed_gate(env, command_name, v0, v1) * settled * over


def front_swing_abduction(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    wheel_ids: tuple[int, ...] = (0, 1),
    tol: float = 0.07,
    v0: float = 1.0,
    v1: float = 2.0,
    max_cmd_y: float = 0.3,
    max_cmd_wz: float = 0.5,
) -> torch.Tensor:
    """Front hip abduction past ``tol`` [rad] from default while the wheel is
    in the air, summed over the front legs, on straight forward commands.

    A10 model_200 at 6 m/s (MuJoCo, FK of the logged joints): the front hips
    swing out to ~10-11 deg late in the swing, the wheel lands ~4.5 cm wider
    than it lifted (A7 200: 2.3 cm) and is dragged back in under load during
    the stance; the stance itself sits at ~3 deg. The rear legs do not do it.
    In the air only, so the stance (and the lateral push it carries) is
    untouched; straight commands only (|vy| < ``max_cmd_y``, |wz| <
    ``max_cmd_wz``), so sidesteps and turns keep their abduction.
    ``asset_cfg``: the front hip joints, in ``wheel_ids`` order."""
    asset: Entity = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_name]
    ids = asset_cfg.joint_ids
    dev = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
    airborne = sensor.data.current_air_time[:, list(wheel_ids)] > 0.0
    excess = torch.clamp(dev.abs() - float(tol), min=0.0) * airborne.float()
    cmd = env.command_manager.get_command(command_name)
    straight = ((cmd[:, 1].abs() < float(max_cmd_y)) & (cmd[:, 2].abs() < float(max_cmd_wz))).float()
    return excess.sum(dim=1) * _forward_speed_gate(env, command_name, v0, v1) * straight


def terrain_fall(
    env: "ManagerBasedRlEnv",
    fall_terms: tuple[str, ...] = ("fell_over", "base_contact", "self_collision"),
    free_columns: tuple[str, ...] = ("flat",),
) -> torch.Tensor:
    """1 x tile difficulty (row / (num_rows - 1)) on the step a real fall ends
    an episode on a terrain column (not ``free_columns``), else 0.

    On top of the flat ``termination`` penalty: the harder the tile, the more a
    fall costs, so on rough ground slowing down beats falling. Reward only
    (the row is privileged; the actor never sees it). A blind policy can only
    feel the ground, so what it learns is "ease off when it feels rough"."""
    terrain = env.scene.terrain
    fell = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in fall_terms:
        if name in env.termination_manager.active_terms:
            fell |= env.termination_manager.get_term(name)
    if terrain is None or getattr(terrain, "terrain_levels", None) is None:
        return torch.zeros(env.num_envs, device=env.device)
    names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    free = torch.zeros(len(names), dtype=torch.bool, device=env.device)
    for name in free_columns:
        if name in names:
            free[names.index(name)] = True
    nrow = int(terrain.terrain_origins.shape[0])
    difficulty = terrain.terrain_levels.float() / max(nrow - 1, 1)
    on_terrain = ~free[terrain.terrain_types.long()]
    return fell.float() * on_terrain.float() * difficulty


def tracking_relaxed(
    env: "ManagerBasedRlEnv",
    relax_func,
    relax_command: str = "twist",
    relax_terrain_scale: float = 0.5,
    relax_free_columns: tuple[str, ...] = ("flat",),
    relax_yaw_threshold: float = 0.5,
    relax_yaw_scale: float = 0.5,
    **term_params,
) -> torch.Tensor:
    """A forward-speed term, scaled down where speed is not the priority:
    ``relax_func(env, **term_params) x s`` with

        s = min(relax_terrain_scale if the env is on a terrain tile (not a
                ``relax_free_columns`` column) else 1,
                relax_yaw_scale if |cmd_wz| > relax_yaw_threshold else 1)

    On flat ground with a straight (or gently steered) command the term is
    exactly the wrapped one, so top speed keeps its full pay. On rough tiles,
    and during clear turns, falling short of the forward command costs half
    as much, so slowing down to stay up, or to make the turn, wins. The two
    never stack (min, not product).

    The tile is privileged; it is read here, in the reward only, never by the
    actor. A blind policy can only feel the ground, so what it can learn is
    "ease off when it feels rough". Wrapper parameters take the ``relax_``
    prefix (as :func:`sprint_relaxed`); the wrapped term's stay at the top
    level of ``params``."""
    assert 0.0 <= relax_terrain_scale <= 1.0 and 0.0 <= relax_yaw_scale <= 1.0
    value = relax_func(env, **term_params)
    scale = torch.ones(env.num_envs, device=env.device)
    terrain = env.scene.terrain
    gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if terrain is not None and gen is not None and getattr(terrain, "terrain_types", None) is not None:
        names = list(gen.sub_terrains.keys())
        free = torch.zeros(len(names), dtype=torch.bool, device=env.device)
        for name in relax_free_columns:
            if name in names:
                free[names.index(name)] = True
        on_terrain = ~free[terrain.terrain_types.long()]
        scale = torch.where(on_terrain, torch.full_like(scale, float(relax_terrain_scale)), scale)
    wz = env.command_manager.get_command(relax_command)[:, 2]
    turning = wz.abs() > float(relax_yaw_threshold)
    scale = torch.where(turning, torch.minimum(scale, torch.full_like(scale, float(relax_yaw_scale))), scale)
    return value * scale


def roll_sin2(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    """``g_y^2`` of the projected gravity = ``sin^2(roll) cos^2(pitch)``: roll
    alone, at every speed and terrain. Use a negative weight.

    Ported from branch Arpit_MoE (``rewards.roll_sin2``, roll_attitude -30).
    B1c model_600 in MuJoCo: g_y^2 mean 0.0003 on a 6 m/s flat run (x30 =
    0.008 /s), 0.0026 on 80 m of uneven at 6 m/s (0.077 /s, roll peak 11.5 deg)."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.square(asset.data.projected_gravity_b[:, 1])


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
    constant ``tau_s``) of ``v - cmd``, ``relu(|mean| - dead_zone)``, from
    ``warmup_s`` after each twist resample. Use a negative weight.

    Ported from branch Arpit_MoE (``rewards.track_bias_avg``, -3 per axis).
    Over ~1 s the per-stride yaw and sway cancel, so only a steady offset (the
    slow heading drift that takes B1c off an 80 m uneven strip: heading -15.6
    deg, lateral -17 m) is charged. B1c model_600 in MuJoCo, x3: 0.007 /s yaw,
    0.000 /s lateral on a 6 m/s flat run; 0.12 / 0.14 /s on uneven.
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


def front_hip_splay(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    outward_sign: tuple[float, ...] = (1.0, -1.0),
    tol: float = 0.035,
    v0: float = 1.0,
    v1: float = 2.0,
    max_cmd_y: float = 0.3,
    max_cmd_wz: float = 0.5,
) -> torch.Tensor:
    """Front hip abduction OUTWARD past ``tol`` [rad] from default, in stance
    and swing alike, summed over the front legs, on straight forward commands.

    The "swimming" posture: B1c model_600 in MuJoCo (6 m/s) holds the front
    hips 3.3 deg outward on average on flat (p95 8.8 deg) and swings them out
    6-8 deg on average, p95 12-16 deg, on uneven, while the rear hips sit 4 deg
    inward. :func:`front_swing_abduction` (airborne only, |dev| > 4 deg) barely
    sees it. Inward abduction is free here; turns and sidesteps (|cmd_wz| >=
    ``max_cmd_wz`` or |cmd_vy| >= ``max_cmd_y``) keep their abduction.
    ``asset_cfg``: the front hip joints; ``outward_sign`` per joint (+1 for a
    left hip, -1 for a right hip: positive rotation about +x swings a left foot
    out)."""
    asset: Entity = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    dev = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
    sign = torch.tensor(outward_sign, device=dev.device, dtype=dev.dtype)
    excess = torch.clamp(dev * sign - float(tol), min=0.0)
    cmd = env.command_manager.get_command(command_name)
    straight = ((cmd[:, 1].abs() < float(max_cmd_y)) & (cmd[:, 2].abs() < float(max_cmd_wz))).float()
    return excess.sum(dim=1) * _forward_speed_gate(env, command_name, v0, v1) * straight


def terrain_only(
    env: "ManagerBasedRlEnv",
    terrain_func,
    terrain_free_columns: tuple[str, ...] = ("flat",),
    **term_params,
) -> torch.Tensor:
    """``terrain_func(env, **term_params)`` on terrain tiles, 0 on the
    ``terrain_free_columns`` (flat). For penalties that would cost top speed
    on flat: B1c model_600 at 6 m/s on flat pays leg action_rate 17.5 x weight
    per second (x0.01 = 0.18 /s), so a 4x weight everywhere would cost ~0.5 /s
    against ~0.7 /s of forward-speed reward. Reward only; the actor never sees
    the tile. Wrapper parameters take the ``terrain_`` prefix; the wrapped
    term's stay at the top level of ``params``."""
    value = terrain_func(env, **term_params)
    terrain = env.scene.terrain
    gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if terrain is None or gen is None or getattr(terrain, "terrain_types", None) is None:
        return torch.zeros_like(value)
    names = list(gen.sub_terrains.keys())
    free = torch.zeros(len(names), dtype=torch.bool, device=env.device)
    for name in terrain_free_columns:
        if name in names:
            free[names.index(name)] = True
    on_terrain = ~free[terrain.terrain_types.long()]
    return value * on_terrain.to(value.dtype)


def rough_zone(
    env: "ManagerBasedRlEnv",
    free_columns: tuple[str, ...] = ("flat",),
    margin: float = 1.0,
) -> torch.Tensor:
    """[B] bool: the robot is on rough ground, judged by its position on its
    tile (reward side only; the actor never sees it).

    A column in ``free_columns`` (flat) is never rough. A column whose
    sub-terrain config has ``max_radius`` (blocks, potholes, hurdles: their
    obstacles all lie inside a square of that half-side around the tile
    centre) is rough only within ``max_radius + margin`` of the centre
    (Chebyshev distance of the trunk from ``env.scene.env_origins``); the rest
    of that tile is a flat deck. Any other column (uneven: bumps over the
    whole tile) is rough everywhere. Per-column half-sides are cached on
    ``env._xt_rough_zone_half``."""
    terrain = env.scene.terrain
    gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if terrain is None or gen is None or getattr(terrain, "terrain_types", None) is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    key = (tuple(free_columns), float(margin))
    cache = getattr(env, "_xt_rough_zone_half", None)
    if cache is None:
        cache = env._xt_rough_zone_half = {}
    half = cache.get(key)
    if half is None:
        vals = []
        for name, sub in gen.sub_terrains.items():
            r = getattr(sub, "max_radius", None)
            if name in free_columns:
                vals.append(-1.0)
            elif r is None:
                vals.append(float("inf"))
            else:
                vals.append(float(r) + float(margin))
        half = cache[key] = torch.tensor(vals, device=env.device)
    asset: Entity = env.scene["robot"]
    off = asset.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    cheb = off.abs().max(dim=1).values
    return cheb <= half[terrain.terrain_types.long()]


def tracking_relaxed_zone(
    env: "ManagerBasedRlEnv",
    relax_func,
    relax_command: str = "twist",
    relax_terrain_scale: float = 0.5,
    relax_free_columns: tuple[str, ...] = ("flat",),
    relax_zone_margin: float = 1.0,
    relax_yaw_threshold: float = 0.5,
    relax_yaw_scale: float = 0.5,
    **term_params,
) -> torch.Tensor:
    """:func:`tracking_relaxed` with the terrain cut applied only inside the
    rough zone (:func:`rough_zone`), not over the whole tile:

        s = min(relax_terrain_scale if rough_zone else 1,
                relax_yaw_scale if |cmd_wz| > relax_yaw_threshold else 1)

    The flat decks around the blocks / potholes / hurdles fields (blocks 12 m,
    potholes 12.5 m, hurdles 30 m half-side on a 100 m tile) get full forward
    pay like the flat column. B2 relaxed the whole tile and lost flat speed
    (MuJoCo 50 m dash held 5.81 -> 5.39-5.48 m/s at iterations 100-300)."""
    assert 0.0 <= relax_terrain_scale <= 1.0 and 0.0 <= relax_yaw_scale <= 1.0
    value = relax_func(env, **term_params)
    scale = torch.ones(env.num_envs, device=env.device)
    rough = rough_zone(env, relax_free_columns, relax_zone_margin)
    scale = torch.where(rough, torch.full_like(scale, float(relax_terrain_scale)), scale)
    wz = env.command_manager.get_command(relax_command)[:, 2]
    turning = wz.abs() > float(relax_yaw_threshold)
    scale = torch.where(turning, torch.minimum(scale, torch.full_like(scale, float(relax_yaw_scale))), scale)
    return value * scale


def rough_zone_only(
    env: "ManagerBasedRlEnv",
    zone_func,
    zone_free_columns: tuple[str, ...] = ("flat",),
    zone_margin: float = 1.0,
    **term_params,
) -> torch.Tensor:
    """``zone_func(env, **term_params)`` inside the rough zone
    (:func:`rough_zone`), 0 elsewhere: :func:`terrain_only` without the flat
    decks of the obstacle tiles. Wrapper parameters take the ``zone_`` prefix;
    the wrapped term's stay at the top level of ``params``."""
    value = zone_func(env, **term_params)
    return value * rough_zone(env, zone_free_columns, zone_margin).to(value.dtype)


def turn_accel_scale(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    accel_free: float = 2.0,
    floor: float = 0.25,
) -> torch.Tensor:
    """``[B]`` forward-pay scale for a commanded turn:
    ``clip(accel_free / (|cmd_vx| * |cmd_wz|), floor, 1)``.

    1 while the commanded centripetal acceleration ``|vx * wz|`` is at most
    ``accel_free`` [m/s^2] (straight runs and gentle turns keep full pay);
    above it the pay falls inversely with that acceleration, down to
    ``floor``. The harder the turn, the less holding the forward command is
    worth, so slowing down to make the turn costs little."""
    cmd = env.command_manager.get_command(command_name)
    accel = (cmd[:, 0] * cmd[:, 2]).abs()
    return torch.clamp(float(accel_free) / accel.clamp_min(1e-6), min=float(floor), max=1.0)


def tracking_relaxed_turn(
    env: "ManagerBasedRlEnv",
    relax_func,
    relax_command: str = "twist",
    relax_terrain_scale: float = 0.5,
    relax_free_columns: tuple[str, ...] = ("flat",),
    relax_zone_margin: float = 1.0,
    relax_turn_accel_free: float = 2.0,
    relax_turn_floor: float = 0.25,
    **term_params,
) -> torch.Tensor:
    """:func:`tracking_relaxed_zone` with the on/off turn cut (``|cmd_wz| >
    threshold`` -> x``relax_yaw_scale``) replaced by :func:`turn_accel_scale`:

        s = min(relax_terrain_scale if rough_zone else 1,
                turn_accel_scale(accel_free, floor))

    B3 halved forward pay in every turn above 0.2 rad/s, the same at 2.5 m/s
    as at 6 m/s. MuJoCo, B3 model_100-599: mean yaw rate 0.74-0.76 of a
    1.0 rad/s command at 2.5 m/s, 0.11-0.24 at 4.5 m/s (0.5 and 1.0 rad/s),
    0.06-0.08 of 0.3 rad/s at 6 m/s, forward speed held at the command."""
    value = relax_func(env, **term_params)
    scale = torch.ones(env.num_envs, device=env.device)
    rough = rough_zone(env, relax_free_columns, relax_zone_margin)
    scale = torch.where(rough, torch.full_like(scale, float(relax_terrain_scale)), scale)
    turn = turn_accel_scale(env, relax_command, relax_turn_accel_free, relax_turn_floor)
    return value * torch.minimum(scale, turn)


def track_ang_vel_z_at_speed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    scale: float = 1.0,
    vx_min: float = 2.0,
    vx_full: float = 4.0,
    wz_min: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Yaw-rate tracking paid only on turns at speed:
    ``clamp(1 - |cmd_wz - w_z| / scale, 0, 1)`` (:func:`track_ang_vel_z_lin`)
    x a ramp on ``|cmd_vx|`` from 0 at ``vx_min`` to 1 at ``vx_full`` [m/s],
    on envs commanded ``|cmd_wz| >= wz_min`` [rad/s]. Adds yaw pay where the
    policy gives the turn up to hold speed, nothing at low speed (where it
    already turns) or on straight commands."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    err = torch.abs(cmd[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
    kernel = torch.clamp(1.0 - err / float(scale), min=0.0, max=1.0)
    ramp = torch.clamp((cmd[:, 0].abs() - float(vx_min)) / max(float(vx_full) - float(vx_min), 1e-6), 0.0, 1.0)
    return kernel * ramp * (cmd[:, 2].abs() >= float(wz_min)).to(kernel.dtype)


def straight_only(
    env: "ManagerBasedRlEnv",
    straight_func,
    straight_command: str = "twist",
    straight_accel_max: float = 2.0,
    **term_params,
) -> torch.Tensor:
    """``straight_func(env, **term_params)`` while the commanded turn is
    gentle (``|cmd_vx * cmd_wz| <= straight_accel_max`` [m/s^2]), 0 in harder
    turns. For terms that pay holding speed itself (:func:`sprint_speed`,
    :func:`launch_speed_deficit`): in a hard turn no speed bonus is paid, and
    what forward speed to keep is left to the tracking terms. Wrapper
    parameters take the ``straight_`` prefix; the wrapped term's stay at the
    top level of ``params``."""
    value = straight_func(env, **term_params)
    cmd = env.command_manager.get_command(straight_command)
    gentle = (cmd[:, 0] * cmd[:, 2]).abs() <= float(straight_accel_max)
    return value * gentle.to(value.dtype)


def yaw_gated(
    env: "ManagerBasedRlEnv",
    gate_func,
    gate_command: str = "twist",
    gate_accel_min: float = 2.0,
    gate_sigma_frac: float = 0.3,
    gate_sigma_min: float = 0.15,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    **term_params,
) -> torch.Tensor:
    """``gate_func(env, **term_params)`` x how well the commanded turn is
    followed, in turns harder than ``gate_accel_min`` [m/s^2] of commanded
    ``|vx * wz|``:

        g = exp(-((cmd_wz - w_z) / sigma)^2),  sigma = max(gate_sigma_frac * |cmd_wz|, gate_sigma_min)

    and 1 in gentler turns and on straight commands. For the forward-speed
    terms: in a hard turn forward speed is paid only while the robot actually
    turns, so holding speed and missing the turn earns nothing, and every gain
    in yaw tracking raises the forward pay at once. Which speed to drive is
    left to the policy. B3c / B3d (MuJoCo): forward speed stayed at the command
    in every hard turn at 3.5-6 m/s, yaw 0.1-0.4 of 1.0-1.5 rad/s. Wrapper
    parameters take the ``gate_`` prefix; the wrapped term's stay at the top
    level of ``params``."""
    value = gate_func(env, **term_params)
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(gate_command)
    hard = (cmd[:, 0] * cmd[:, 2]).abs() > float(gate_accel_min)
    sigma = torch.clamp(float(gate_sigma_frac) * cmd[:, 2].abs(), min=float(gate_sigma_min))
    err = cmd[:, 2] - asset.data.root_link_ang_vel_b[:, 2]
    g = torch.exp(-torch.square(err / sigma))
    return value * torch.where(hard, g, torch.ones_like(g))


def stability_gated(
    env: "ManagerBasedRlEnv",
    stab_func,
    stab_free_columns: tuple[str, ...] = ("flat",),
    stab_zone_margin: float = 1.0,
    stab_tilt_free_deg: float = 10.0,
    stab_tilt_sigma_deg: float = 15.0,
    stab_rate_free: float = 1.0,
    stab_rate_sigma: float = 2.0,
    stab_floor: float = 0.3,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    **term_params,
) -> torch.Tensor:
    """``stab_func(env, **term_params)`` x how steady the trunk is, inside the
    rough zone (:func:`rough_zone`) only:

        g = max(stab_floor, exp(-(tilt_excess / sigma_tilt)^2 - (rate_excess / sigma_rate)^2))

    with ``tilt_excess`` the trunk tilt (from the projected gravity) beyond
    ``stab_tilt_free_deg`` [deg] and ``rate_excess`` the roll / pitch rate
    norm beyond ``stab_rate_free`` [rad/s]; 1 outside the rough zone (flat
    column, flat decks of the obstacle tiles). For the forward-speed terms:
    on rough ground speed pays fully only while the trunk stays steady, so
    easing off when it bounces or tips is cheap. Tilt and body rates are what
    the actor already feels through the IMU; the rough zone is read here, in
    the reward, only. ``stab_floor`` keeps part of the pay so the gate cannot
    make standing still the best answer. Wrapper parameters take the
    ``stab_`` prefix; the wrapped term's stay at the top level of ``params``.

    B3c model_100, full sweep: 2 falls, both stacked bars (10 kg corner COM,
    3 x 250 N pushes, random friction, 20 ms latency, noise), at 6.5 / 10.9 m,
    tilt 71-72 deg."""
    value = stab_func(env, **term_params)
    asset: Entity = env.scene[asset_cfg.name]
    gz = asset.data.projected_gravity_b[:, 2].clamp(-1.0, 1.0)
    tilt = torch.rad2deg(torch.acos(-gz))
    rate = torch.linalg.norm(asset.data.root_link_ang_vel_b[:, :2], dim=1)
    t = torch.clamp(tilt - float(stab_tilt_free_deg), min=0.0) / float(stab_tilt_sigma_deg)
    r = torch.clamp(rate - float(stab_rate_free), min=0.0) / float(stab_rate_sigma)
    g = torch.clamp(torch.exp(-(t * t + r * r)), min=float(stab_floor))
    rough = rough_zone(env, stab_free_columns, stab_zone_margin)
    return value * torch.where(rough, g, torch.ones_like(g))
