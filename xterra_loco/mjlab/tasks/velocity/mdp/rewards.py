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


def speed_gated(
    env: "ManagerBasedRlEnv",
    _inner: str,
    _cmd: str = "twist",
    _v0: float = 3.2,
    _v1: float = 4.2,
    **inner_params,
) -> torch.Tensor:
    """``inner(env, **inner_params) * speed_gate``: the inner term only counts in
    the running regime (0 up to a commanded |vx| of ``_v0``, full from ``_v1``).

    Counterpart of :func:`speed_relaxed` (which fades a term with speed): terms
    that shape a running stride should not reach into the rolling and stair
    behaviour below ``_v0``. Same ``_inner`` convention and resolver cache.
    """
    fn = _SPEED_RELAXED_INNER.get(_inner)
    if fn is None:
        mod, name = _inner.rsplit(".", 1)
        fn = getattr(importlib.import_module(mod), name)
        _SPEED_RELAXED_INNER[_inner] = fn
    return fn(env, **inner_params) * speed_gate(env, _cmd, _v0, _v1)


def trot_gait(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    std: float = 0.1,
    max_err: float = 0.2,
    overlap_tol: float = 0.05,
) -> torch.Tensor:
    """Clock-free diagonal-trot guidance, paid in proportion to :func:`speed_gate`.

    The :func:`lateral_trot_sync` kernel (FL-RR and FR-RL synchronised in
    air/contact time, the two pairs anti-synchronised) gated on the forward
    command instead of the lateral one, times :func:`bound_gait`'s
    ``1 - overlap`` (all four wheels down together for more than
    ``overlap_tol`` pays nothing, so rolling earns 0). Hound (Shin et al.) adds
    a diagonal-trot reward for its 6.5 m/s run. Wheel order in the contact
    sensor: FL, FR, RL, RR. In [0, 1].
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
    all_down = torch.minimum(torch.minimum(con[:, 0], con[:, 1]),
                             torch.minimum(con[:, 2], con[:, 3]))
    overlap = torch.clamp(all_down / overlap_tol, max=1.0)
    return speed_gate(env, command_name, v0, v1) * sync * asyncr * (1.0 - overlap)


class wheel_swing_height:
    """Per-touchdown swing-height error in the running regime.

    While a wheel is airborne its peak clearance is tracked (wheel bottom over
    the highest ground in its terrain patch: ``min`` over the patch rays of the
    axle clearance, minus ``wheel_radius``). At touchdown it pays
    ``min((peak / target_height - 1)^2, max_cost)`` and the peak is cleared;
    the sum over wheels is scaled by :func:`speed_gate`. Same shape as mjlab's
    ``feet_swing_height``, evaluated once per landing so it cannot be
    integrated into a per-step incentive; Hound (Shin et al.) adds a swing
    clearance term for the same reason: above ~3.9 m/s a wheel that scuffs
    the ground spinning at its 45 rad/s limit brakes the robot.

    ``height_sensor_name``: a ``TerrainHeightSensor`` framed on the four axle
    sites (FL, FR, RL, RR), any reduction. ``sensor_name``: the wheel contact
    sensor (same wheel order).
    """

    def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRlEnv"):
        del cfg
        self.peak = torch.zeros(env.num_envs, 4, device=env.device)
        self.step_dt = env.step_dt

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.peak[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        sensor_name: str,
        height_sensor_name: str,
        command_name: str,
        target_height: float = 0.08,
        wheel_radius: float = 0.086,
        max_cost: float = 1.0,
        v0: float = 3.2,
        v1: float = 4.2,
    ) -> torch.Tensor:
        contact: ContactSensor = env.scene[sensor_name]
        air = contact.data.current_air_time
        assert air is not None
        h = env.scene[height_sensor_name].data.heights
        if h.dim() == 3:
            h = h.min(dim=-1).values
        clearance = torch.clamp(h - wheel_radius, min=0.0, max=1.0)
        self.peak = torch.where(air > 0.0, torch.maximum(self.peak, clearance), self.peak)
        first = contact.compute_first_contact(self.step_dt)
        err = torch.clamp(torch.square(self.peak / target_height - 1.0), max=max_cost)
        cost = torch.sum(err * first.float(), dim=1)
        self.peak = torch.where(first, torch.zeros_like(self.peak), self.peak)
        return cost * speed_gate(env, command_name, v0, v1)


# --------------------------------------------------------------------------- #
# Stride stage: stroke past the wheels' rolling limit inside the motors' MOR  #
# --------------------------------------------------------------------------- #
def _heading_forward_xy(asset: Entity) -> torch.Tensor:
    """``[B, 2]`` unit forward vector of the trunk's heading (yaw only)."""
    heading = asset.data.heading_w
    return torch.stack((torch.cos(heading), torch.sin(heading)), dim=-1)


_WHEEL_LEG_JOINT_IDS: dict = {}


def wheel_spin_speed(asset: Entity, wheel_cfg: SceneEntityCfg, absolute: bool = True) -> torch.Tensor:
    """Wheel spin about its axle [rad/s], ``[B, W]`` in ``wheel_cfg`` order.

    ``absolute=False``: the wheel JOINT speed (wheel relative to its calf), what
    the wheel motor and its torque-speed curve see.

    ``absolute=True``: the spin of the wheel body in the world, which is what
    rolls on the ground: ``qd_wheel + qd_thigh + qd_calf + w_base . axle``. The
    wheel motor sits on the calf, so a leg sweeping back at ``w`` rad/s carries
    the wheel round with it and the rim gains ``w R`` over the joint speed
    (0.86 m/s at 10 rad/s). The thigh, calf and wheel axes are all the axle;
    the hip (abduction) axis is perpendicular to it and only tilts it:
    ``axle = (0, cos q_hip, sin q_hip)`` in the base frame. Checked against
    ``mj_objectVelocity`` on the compiled model (difference 2e-14 rad/s).

    The wheel joints must be named ``<LEG>_wheel_joint`` with ``<LEG>_hip_joint``,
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
        legs = [n[: -len("_wheel_joint")] for n in wheel_names]
        assert all(n.endswith("_wheel_joint") for n in wheel_names), wheel_names
        ids = tuple([names.index(f"{leg}_{j}_joint") for leg in legs] for j in ("hip", "thigh", "calf"))
        _WHEEL_LEG_JOINT_IDS[key] = ids
    hip_ids, thigh_ids, calf_ids = ids
    a = asset.data.joint_pos[:, hip_ids]
    w_b = asset.data.root_link_ang_vel_b
    carried = w_b[:, 1:2] * torch.cos(a) + w_b[:, 2:3] * torch.sin(a)
    return qd[:, wheel_ids] + qd[:, thigh_ids] + qd[:, calf_ids] + carried


def _stance(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    """``[B, 4]`` float, 1 for a wheel in ground contact (FL, FR, RL, RR)."""
    contact: ContactSensor = env.scene[sensor_name]
    con = contact.data.current_contact_time
    assert con is not None
    return (con > 0.0).float()


def motor_operating_region(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    max_excess: float = 1.0,
) -> torch.Tensor:
    """Hound's motor-operating-region (MOR) constraint as a penalty (Shin et
    al., "Reinforcement Learning for High-Speed Quadrupedal Locomotion With
    Motor Operating Region Constraints").

    The PD law asks for ``tau_des = kp (q* - q) + kd (qd* - qd)``; the motor can
    only deliver the torque-speed region that mjlab's ``dc_motor_clip`` draws:
    ``sat (-1 - w/w_nl) <= tau <= sat (1 - w/w_nl)``, capped at +-effort_limit.
    A demand outside it is silently clipped, so the leg does not do what the
    policy planned exactly when it is fastest. Paid per joint as
    ``(excess / sat)^2`` (excess clamped at ``max_excess`` sat), summed over the
    selected joints: 0 anywhere inside the region, so torque and power up to the
    edge of the MOR stay free (the box-torque / energy penalties are what the
    stride task relaxes at speed). Uses each actuator's runtime gains and
    limits, so it follows domain randomisation.
    """
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    n = asset.data.joint_pos.shape[1]
    sel = torch.zeros(n, dtype=torch.bool, device=env.device)
    sel[jids] = True
    total = torch.zeros(env.num_envs, device=env.device)
    for a in asset.actuators:
        if not hasattr(a, "saturation_effort") or a.saturation_effort is None:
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


def stance_stroke(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    s_max: float = 2.0,
    v0: float = 3.2,
    v1: float = 4.2,
) -> torch.Tensor:
    """Push on the ground, return through the air: the stroke that carries the
    trunk past its wheels.

    For a grounded wheel ``i`` the stroke speed is the trunk's forward speed
    minus its axle's, both along the heading: ``s_i = (v_base - v_axle_i) . f``
    -- how fast the leg sweeps its wheel backwards under the body. A wheel
    rolls without slip at ``omega R = v_axle``, so ``v_base = omega R + s``:
    the stroke is exactly the speed the legs add on top of the wheels (the
    wheels roll out at 40 rad/s x 0.086 = 3.44 m/s, and above 45 rad/s a
    grounded wheel can only brake). A stroke of 1.6 m/s is a thigh speed of
    only ~4.5 rad/s (dx/dthigh = 0.354 m/rad), where the 40 N.m hip/thigh motor
    still has ~76 % of its torque; running purely on the legs at 5 m/s would
    need ~14 rad/s and leave it ~25 %.

    SIGNED: sweeping a grounded wheel forward costs as much as sweeping it back
    pays, so a leg that oscillates in contact earns nothing; only "back on the
    ground, forward in the air" (a stride) pays on average. Summed over the
    grounded wheels, clipped per wheel at ``s_max`` and normalised so two
    stance wheels at ``s_max`` (a trot or a bound) give 1, clamped to [-1, 1];
    scaled by :func:`speed_gate` on the forward command.
    """
    asset: Entity = env.scene[asset_cfg.name]
    f = _heading_forward_xy(asset)                                    # [B, 2]
    v_base = torch.sum(asset.data.root_link_lin_vel_w[:, :2] * f, dim=-1)
    v_axle = torch.sum(asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2] * f.unsqueeze(1), dim=-1)
    s = torch.clamp(v_base.unsqueeze(1) - v_axle, min=-s_max, max=s_max) / s_max
    r = torch.clamp(torch.sum(s * _stance(env, sensor_name), dim=1) / 2.0, min=-1.0, max=1.0)
    return r * speed_gate(env, command_name, v0, v1)


def stance_leg_power(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    p_ref: float = 200.0,
    deficit_band: float = 0.5,
    v0: float = 3.2,
    v1: float = 4.2,
) -> torch.Tensor:
    """Net mechanical power the grounded legs put in, while the trunk is slower
    than commanded.

    ``P = sum_{legs with a grounded wheel} sum_{hip, thigh, calf} tau * qd``
    [W] (delivered torque, so it already lives inside the MOR), signed: the
    negative work of a landing or of a leg braking the trunk is charged against
    the push that follows, so a springy bounce nets ~0. Paid as
    ``clamp(P / p_ref, -1, 1)`` times :func:`speed_gate` times a deficit gate
    ``clamp((cmd_x - v_x) / deficit_band, 0, 1)``: power is only worth paying
    for while it is still needed to reach the command (above it, work only
    heats motors). ``asset_cfg.joint_ids`` must list the 12 leg joints in leg
    order FL, FR, RL, RR (hip, thigh, calf each) to match the contact sensor.
    """
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    p = asset.data.qfrc_actuator[:, jids] * asset.data.joint_vel[:, jids]
    p_leg = p.view(env.num_envs, 4, -1).sum(dim=-1)                   # [B, 4]
    power = torch.sum(p_leg * _stance(env, sensor_name), dim=1)
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    v_x = asset.data.root_link_lin_vel_b[:, 0]
    deficit = torch.clamp((cmd_x - v_x) / max(deficit_band, 1e-6), min=0.0, max=1.0)
    r = torch.clamp(power / p_ref, min=-1.0, max=1.0)
    return r * deficit * speed_gate(env, command_name, v0, v1)


def beyond_roll_speed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v_roll: float = 3.2,
    ramp: float = 0.4,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Share of the commanded speed above ``v_roll`` that is actually reached
    (ported from Manit's Phase 5, ``origin/manit:mdp/phase5_rewards.py``).

    ``clamp((v_x - v_roll) / (cmd_x - v_roll), 0, 1)``, faded in over ``ramp``
    m/s of forward command past ``v_roll``. Linear, so every extra 0.1 m/s past
    the wheels is paid even where the exp tracking kernel is flat; overshoot is
    not paid.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    v_x = asset.data.root_link_lin_vel_b[:, 0]
    excess = torch.clamp((v_x - v_roll) / (cmd_x - v_roll).clamp(min=0.1), 0.0, 1.0)
    fade = torch.clamp((cmd_x - v_roll) / max(ramp, 1e-6), 0.0, 1.0)
    return excess * fade


# --------------------------------------------------------------------------- #
# Stride3 stage: steering, symmetry, touchdown and safety terms at speed       #
# --------------------------------------------------------------------------- #
def _yaw_target(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    """The yaw rate the rewards pay for: ``yaw_target`` of an
    ``XTerraStrideVelocityCommand`` (the command clipped to its lateral
    acceleration envelope), else the raw yaw command."""
    term = env.command_manager.get_term(command_name)
    target = getattr(term, "yaw_target", None)
    if target is None:
        return env.command_manager.get_command(command_name)[:, 2]
    return target


def track_ang_vel_z_percmd_safe_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.4,
    std_min: float = 0.25,
    std_max: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """:func:`track_ang_vel_z_percmd_exp` against the envelope-clipped yaw target
    (``XTerraStrideVelocityCommand.yaw_target``): an RC stick at full deflection
    at 5 m/s pays for turning at the safe rate, not for tipping over."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd_yaw = _yaw_target(env, command_name)
    err2 = torch.square(cmd_yaw - asset.data.root_link_ang_vel_b[:, 2])
    k_eff = (
        k
        if getattr(env, "_xt_speed_stdk_yaw", None) is None
        else _axis_band_k(env, "yaw", cmd_yaw.abs())
    )
    std = torch.clamp(k_eff * cmd_yaw.abs(), std_min, std_max)
    return torch.exp(-err2 / (std * std))


def track_ang_vel_z_safe_lin(
    env: "ManagerBasedRlEnv",
    scale: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """:func:`track_ang_vel_z_lin` against the envelope-clipped yaw target."""
    asset: Entity = env.scene[asset_cfg.name]
    err = torch.abs(_yaw_target(env, command_name) - asset.data.root_link_ang_vel_b[:, 2])
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


class roll_lowpass:
    """Squared low-pass roll: ``ema(g_y)^2``, ``g_y`` the base-frame gravity y
    component (``sin(roll)`` for small pitch), ``ema`` with time constant
    ``tau_s``.

    A stride rolls the trunk inside every period; that oscillation averages
    out of the EMA and costs ~nothing. A CONSTANT lean (stride2 model_3500:
    -7.1 deg, right legs splayed 0.3 rad more than the left) survives the
    filter and is charged in full, at every speed. Not speed-relaxed on
    purpose: ``flat_orientation`` is relaxed x(1 - 0.5g) at speed, which is
    where the lean grew.
    """

    def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRlEnv"):
        self.ema = torch.zeros(env.num_envs, device=env.device)
        self.alpha = min(1.0, env.step_dt / max(float(cfg.params.get("tau_s", 0.5)), 1e-6))

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.ema[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        tau_s: float = 0.5,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> torch.Tensor:
        del tau_s  # read at construction
        asset: Entity = env.scene[asset_cfg.name]
        gy = asset.data.projected_gravity_b[:, 1]
        self.ema = (1.0 - self.alpha) * self.ema + self.alpha * gy
        return torch.square(self.ema)


class touchdown_rim_match:
    """Per touchdown: ``|omega R - v_axle,fwd|``, the wheel rim speed against the
    axle's forward ground speed, at each wheel's first contact (clipped at
    ``max_mismatch``), summed over wheels, times :func:`speed_gate`.

    At 5.2 m/s the swing axle lands faster than the wheel can ever spin (45
    rad/s x 0.086 m = 3.87 m/s), so the landing skids (stride2 model_3500:
    0.36-0.47 m/s mean at first contact, p90 up to 1.13 m/s on the rear
    wheels) unless the leg is already sweeping back when it lands (swing-leg
    retraction): the axle then touches down at about the rim speed. Charged
    once per landing, longitudinal only: a whole-stance slip penalty is what
    killed the leg push before (``wheel_slip`` is sideways-only for that
    reason). ``pre_contact_height`` > 0 adds the same mismatch, times
    ``pre_weight``, for airborne wheels closer than that to the ground
    (``height_sensor_name``: a terrain sensor on the axle sites), so the
    signal arrives before the skid.

    ``absolute_spin`` (default False = behaviour up to 16 Nov, kept so older
    tasks train as they did): with False, ``omega`` is the wheel JOINT speed,
    which leaves out the spin the sweeping leg gives the wheel
    (:func:`wheel_spin_speed`). A skid-free landing with the leg already
    retracting at ``w`` rad/s is then charged ``0.086 w`` m/s of "mismatch"
    (0.86 m/s at 10 rad/s), i.e. the term taxes swing-leg retraction, the
    very thing it was written to reward. Set True in new tasks.

    ``one_sided`` (default False = symmetric ``|rim - v_axle|``): with True only
    a rim SLOWER than the ground is charged, ``clamp(v_axle - rim, 0)``: the
    braking skid. A rim faster than the ground is the wheel spending its
    stored spin as forward thrust, not a loss. Speed5 (symmetric, absolute
    spin) learned to slow its front wheels to 22 rad/s before touchdown (39
    before) to avoid that charge and lost 0.67 m/s of wheel speed on every
    front stance (repo ``docs/doc.md`` sections 45-46).
    """

    def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRlEnv"):
        del cfg
        self.step_dt = env.step_dt

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        sensor_name: str,
        command_name: str,
        asset_cfg: SceneEntityCfg,
        wheel_cfg: SceneEntityCfg,
        wheel_radius: float = 0.086,
        max_mismatch: float = 2.0,
        height_sensor_name: str | None = None,
        pre_contact_height: float = 0.0,
        pre_weight: float = 0.0,
        v0: float = 3.2,
        v1: float = 4.2,
        absolute_spin: bool = False,
        one_sided: bool = False,
    ) -> torch.Tensor:
        asset: Entity = env.scene[asset_cfg.name]
        contact: ContactSensor = env.scene[sensor_name]
        f = _heading_forward_xy(asset)
        v_axle = torch.sum(asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2] * f.unsqueeze(1), dim=-1)
        rim = wheel_spin_speed(asset, wheel_cfg, absolute=absolute_spin) * wheel_radius
        if one_sided:
            mis = torch.clamp(v_axle - rim, min=0.0, max=max_mismatch)
        else:
            mis = torch.clamp(torch.abs(rim - v_axle), max=max_mismatch)
        first = contact.compute_first_contact(self.step_dt).float()
        cost = torch.sum(mis * first, dim=1)
        if pre_weight > 0.0 and pre_contact_height > 0.0 and height_sensor_name:
            h = env.scene[height_sensor_name].data.heights
            if h.dim() == 3:
                h = h.min(dim=-1).values
            air = contact.data.current_air_time
            assert air is not None
            near = (air > 0.0) & ((h - wheel_radius) < pre_contact_height)
            cost = cost + pre_weight * torch.sum(mis * near.float(), dim=1)
        return cost * speed_gate(env, command_name, v0, v1)


def tilt_margin(
    env: "ManagerBasedRlEnv",
    limit_deg: float = 25.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``clamp(|roll| - lim, 0)^2 + clamp(|pitch| - lim, 0)^2`` [rad^2].

    The hardware cuts out (and the run is over) at 70 deg of roll or pitch. On
    10 cm uneven ground at 5-6 m/s stride2 model_3500 reached 20-21 deg; this
    keeps a margin, at every speed, without touching the stride's normal
    +-10 deg."""
    asset: Entity = env.scene[asset_cfg.name]
    g = asset.data.projected_gravity_b
    roll = torch.atan2(g[:, 1].abs(), -g[:, 2])
    pitch = torch.asin(torch.clamp(g[:, 0].abs(), max=1.0))
    lim = math.radians(limit_deg)
    return (torch.square(torch.clamp(roll - lim, min=0.0))
            + torch.square(torch.clamp(pitch - lim, min=0.0)))


class launch_accel:
    """Forward acceleration off the line: ``clamp(a_x / a_ref, -1, 1)`` while an
    at-rest dash start's launch window is open
    (``XTerraStrideVelocityCommand.launch_time_left > 0``) and the trunk is
    still below ``frac`` of the forward command.

    stride2 model_3500 reaches 3 m/s at 2 m but 5 m/s only at 12 m: ~0.5-1
    m/s^2 over the 3 -> 5 m/s stretch, against a ~7.7 m/s^2 tip-back limit.
    Tracking kernels give little gradient that far from the command and
    gamma = 0.99 sees ~2 s ahead, so the gait transition is slow; this pays
    for making it sooner. Slowing down inside the window costs.
    """

    def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRlEnv"):
        del cfg
        self.prev = torch.zeros(env.num_envs, device=env.device)
        self.dt = env.step_dt

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.prev[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        command_name: str,
        a_ref: float = 2.0,
        frac: float = 0.9,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> torch.Tensor:
        asset: Entity = env.scene[asset_cfg.name]
        vx = asset.data.root_link_lin_vel_b[:, 0]
        a = (vx - self.prev) / self.dt
        self.prev = vx.clone()
        term = env.command_manager.get_term(command_name)
        left = getattr(term, "launch_time_left", None)
        if left is None:
            return torch.zeros_like(vx)
        cmd_x = env.command_manager.get_command(command_name)[:, 0]
        active = (left > 0.0) & (vx < frac * cmd_x)
        return torch.clamp(a / a_ref, min=-1.0, max=1.0) * active.float()


def motor_speed_reserve(
    env: "ManagerBasedRlEnv",
    u0: float = 0.8,
    max_excess: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Speed shoulder against each MOTOR's no-load speed: ``u = |qd| / w_nl``,
    ``sum ((u - u0) / (1 - u0))^2`` over the selected joints, excess clamped at
    ``max_excess``. Uses ``velocity_limit_motor`` (the ``dc_motor_clip``
    intercept: 19.03 rad/s hip/thigh, 9.52 rad/s calf), not the actuator's
    ``cfg.velocity_limit`` that :func:`joint_velocity_reserve` reads. At
    ``u = 0.8`` only 20 % of stall torque is left; stride2 model_3500 runs its
    calves above that 25 % of the time (mostly in swing)."""
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    n = asset.data.joint_vel.shape[1]
    sel = torch.zeros(n, dtype=torch.bool, device=env.device)
    sel[jids] = True
    total = torch.zeros(env.num_envs, device=env.device)
    for a in asset.actuators:
        vnl = getattr(a, "velocity_limit_motor", None)
        if vnl is None:
            continue
        ids = a.target_ids
        keep = sel[ids]
        if not bool(keep.any()):
            continue
        u = asset.data.joint_vel[:, ids].abs() / vnl
        ex = torch.clamp((u - u0) / (1.0 - u0), min=0.0, max=max_excess)
        total = total + torch.sum(torch.square(ex) * keep.float(), dim=1)
    return total


def all_airborne_excess(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    max_air_s: float = 0.12,
) -> torch.Tensor:
    """Seconds by which the current all-wheels-airborne phase exceeds
    ``max_air_s`` (0 while any wheel is down). A support knob: stride2
    model_3500 has no wheel down 43 % of the time at 5.2 m/s."""
    contact: ContactSensor = env.scene[sensor_name]
    air = contact.data.current_air_time
    con = contact.data.current_contact_time
    assert air is not None and con is not None
    all_air = (con <= 0.0).all(dim=1)
    return torch.clamp(air.min(dim=1).values - max_air_s, min=0.0) * all_air.float()


def airborne_share_excess(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    share_max: float = 0.4,
    tau_s: float = 0.5,
    v0: float = 3.5,
    v1: float = 4.0,
) -> torch.Tensor:
    """Running share of time with NO wheel on the ground, above ``share_max``.

    Per env, an EMA (time constant ``tau_s``) of the all-wheels-airborne
    indicator; returns ``clamp((ema - share_max) / (1 - share_max), 0, 1)`` times
    :func:`speed_gate`. Speed2 ``model_700`` (motor_usage, 15 Nov) is airborne
    62-68 % of the time at 6-8 m/s with each wheel down 12 % of the time: the
    push is squeezed into short stances (thigh at peak torque and power) and
    every landing after a long flight loads the knee (10 kg: calf stance torque
    p95 100 %, -71 to -104 W braking). Charging the share past ``share_max``
    asks for a flatter, longer-contact stride without fixing a gait. The EMA
    restarts at ``share_max`` (neutral) on the first steps of an episode."""
    contact: ContactSensor = env.scene[sensor_name]
    con = contact.data.current_contact_time
    assert con is not None
    all_air = (con <= 0.0).all(dim=1).float()
    ema = getattr(env, "_xt_air_share_ema", None)
    if ema is None or ema.shape[0] != env.num_envs:
        ema = torch.full((env.num_envs,), float(share_max), device=env.device)
    ema = torch.where(env.episode_length_buf <= 1, torch.full_like(ema, float(share_max)), ema)
    a = min(env.step_dt / max(tau_s, 1e-6), 1.0)
    ema = (1.0 - a) * ema + a * all_air
    env._xt_air_share_ema = ema
    ex = torch.clamp((ema - share_max) / max(1.0 - share_max, 1e-6), min=0.0, max=1.0)
    return ex * speed_gate(env, command_name, v0, v1)


def stance_brake_power(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    p_ref: float = 100.0,
    max_ratio: float = 3.0,
) -> torch.Tensor:
    """Braking (negative) mechanical power of the legs whose wheel is on the
    ground: ``sum_legs stance * sum_{hip, thigh, calf} relu(-tau * qd) / p_ref``,
    clamped at ``max_ratio``. The landing cost the knee pays: Speed2
    ``model_700`` with 10 kg brakes -71 to -104 W per calf in stance (0 W of
    that is useful work). ``asset_cfg.joint_ids`` lists the 12 leg joints in leg
    order FL, FR, RL, RR (hip, thigh, calf each), as for
    :func:`stance_leg_power`."""
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    p = asset.data.qfrc_actuator[:, jids] * asset.data.joint_vel[:, jids]
    brake = torch.clamp(-p, min=0.0).view(env.num_envs, 4, -1).sum(dim=-1)   # [B, 4]
    total = torch.sum(brake * _stance(env, sensor_name), dim=1) / max(p_ref, 1e-6)
    return torch.clamp(total, max=max_ratio)


def joint_end_stop(
    env: "ManagerBasedRlEnv",
    margin: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``sum clamp(q - (q_max - margin), 0) + clamp((q_min + margin) - q, 0)``
    [rad] against the HARD joint range (the MJCF limit the joint stops on).

    stride2 model_3500 drives its calves into their extension stop (-0.86 rad)
    in stance: RL calf past it 12 % of the time at 5 m/s, up to 0.07 rad deep
    (MuJoCo's soft limit constraint), the leaderboard proxy's negative
    joint-limit margin on every high-speed rollout. ``joint_pos_limits`` only
    charges linearly from 0.9 of the range at weight -1, which the stride pays
    happily; this keeps ``margin`` off the stop itself."""
    asset: Entity = env.scene[asset_cfg.name]
    lim = asset.data.joint_pos_limits[:, asset_cfg.joint_ids]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    over = torch.clamp(q - (lim[..., 1] - margin), min=0.0)
    under = torch.clamp((lim[..., 0] + margin) - q, min=0.0)
    return torch.sum(over + under, dim=1)


def hip_tuck(
    env: "ManagerBasedRlEnv",
    limit: float = 0.25,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``sum clamp(inward hip angle - limit, 0)^2`` over the four hips
    (``asset_cfg.joint_names``: FL, FR, RL, RR hips in that order). Inward =
    toward the body's mid-plane: ``-q`` for the left hips, ``+q`` for the right
    (all hips rotate about the same +x axis).

    stride2 model_3500 runs with its right legs tucked ~0.3-0.4 rad under the
    body (left ~0.1): the -7 deg lean, and in two of the proxy's Monte-Carlo
    worlds (right turn at 3.6-4 m/s, 7-10 kg) the FR thigh hits the trunk,
    which fails "no self-collisions"."""
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    side = q.new_tensor((-1.0, 1.0, -1.0, 1.0))
    inward = q * side
    return torch.sum(torch.square(torch.clamp(inward - limit, min=0.0)), dim=1)


# --------------------------------------------------------------------------- #
# stride3_gait: pay for clearing the ground, not just for the stroke          #
# --------------------------------------------------------------------------- #
def swing_peak_state(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    height_sensor_name: str,
    wheel_radius: float = 0.086,
    min_air_s: float = 0.04,
) -> dict:
    """Per-wheel swing clearance for this step (cached: later callers reuse it).

    Clearance = wheel bottom over the HIGHEST ground in the wheel's terrain
    patch (``min`` over the patch rays of the axle height, minus
    ``wheel_radius``), so it is terrain-relative: skimming over 10 cm bumps
    reads as ~0, not as the bump height. While a wheel is airborne its peak is
    tracked; at its first contact the peak is moved to ``last`` (the clearance
    of the swing that just ended, held through the following stance) and
    ``landed`` carries it for that one step. Only air phases of at least
    ``min_air_s`` count as a swing: contact flicker in stance (one policy step
    off the ground with no lift, frequent at speed) neither pays nor resets
    ``last``; a real 3.75 Hz stride swings for ~0.2 s.

    Returns ``peak`` (current swing), ``last``, ``landed`` (0 except at
    touchdown), ``first`` (bool, a counted swing landed this step), all ``[B, 4]`` in the
    contact sensor's wheel order (FL, FR, RL, RR). Fresh episodes start at 0.
    """
    step = int(env.common_step_counter)
    cache = getattr(env, "_xt_swing", None)
    if cache is not None and cache.get("step") == step and cache.get("n") == env.num_envs:
        return cache
    contact: ContactSensor = env.scene[sensor_name]
    air = contact.data.current_air_time
    last_air = contact.data.last_air_time
    assert air is not None and last_air is not None
    h = env.scene[height_sensor_name].data.heights
    if h.dim() == 3:
        h = h.min(dim=-1).values
    clearance = torch.clamp(h - wheel_radius, min=0.0, max=1.0)

    prev = cache if (cache is not None and cache.get("n") == env.num_envs) else None
    peak = prev["peak"].clone() if prev else torch.zeros_like(clearance)
    last = prev["last"].clone() if prev else torch.zeros_like(clearance)
    fresh = env.episode_length_buf <= 1
    peak[fresh] = 0.0
    last[fresh] = 0.0

    peak = torch.where(air > 0.0, torch.maximum(peak, clearance), peak)
    touchdown = contact.compute_first_contact(env.step_dt)
    first = touchdown & (last_air >= min_air_s)
    landed = torch.where(first, peak, torch.zeros_like(peak))
    last = torch.where(first, peak, last)
    peak = torch.where(touchdown, torch.zeros_like(peak), peak)

    cache = {"step": step, "n": env.num_envs, "peak": peak, "last": last,
             "landed": landed, "first": first}
    env._xt_swing = cache
    return cache


def clearance_quality(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    height_sensor_name: str,
    h_gate: float = 0.04,
    wheel_radius: float = 0.086,
) -> torch.Tensor:
    """``[B, 4]`` in [0, 1]: clearance of each wheel's last swing / ``h_gate``."""
    s = swing_peak_state(env, sensor_name, height_sensor_name, wheel_radius)
    return torch.clamp(s["last"] / h_gate, min=0.0, max=1.0)


def swing_clearance(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    height_sensor_name: str,
    command_name: str,
    target_height: float = 0.05,
    wheel_radius: float = 0.086,
    v0: float = 3.2,
    v1: float = 4.2,
) -> torch.Tensor:
    """Positive per-touchdown clearance PAY in the running regime.

    At each first contact a wheel earns ``clip(peak / target_height, 0, 1)``
    (summed over wheels, scaled by :func:`speed_gate`). Replaces
    :func:`wheel_swing_height`'s ``(peak / target - 1)^2`` cost, which charged
    a 6 cm lift as much as no lift against a 3 cm target and paid nothing for
    clearing the ground: with every other running term blind to swing height
    the stride settles on the lowest swing that keeps the stroke going
    (stride3 model_1500: terrain-relative clearance p10 2 / p50 3.9 cm in
    training, knees clipping 10 cm bumps). Saturates at the target, so it
    never pays for a pointlessly high step.
    Once per landing, so weight it like the other per-touchdown terms.
    """
    s = swing_peak_state(env, sensor_name, height_sensor_name, wheel_radius)
    pay = torch.clamp(s["landed"] / target_height, min=0.0, max=1.0) * s["first"].float()
    return pay.sum(dim=1) * speed_gate(env, command_name, v0, v1)


def stance_stroke_cleared(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    height_sensor_name: str,
    s_max: float = 2.0,
    h_gate: float = 0.04,
    floor: float = 0.5,
    wheel_radius: float = 0.086,
    v0: float = 3.2,
    v1: float = 4.2,
) -> torch.Tensor:
    """:func:`stance_stroke` with each wheel's BACKWARD stroke paid in
    proportion to how well its previous swing cleared the ground.

    Per wheel ``f = floor + (1 - floor) * clip(last_clearance / h_gate, 0, 1)``
    multiplies the positive (backward) part of its stroke; the negative part
    (sweeping a grounded wheel forward) is charged in full. With ``floor`` 0.5
    and ``h_gate`` 5 cm a 2 cm swing keeps 70 % of the pay: the stroke still
    carries the speed, but "push on the ground, return THROUGH THE AIR" is
    what earns all of it. Same normalisation and speed gate as
    :func:`stance_stroke`.
    """
    asset: Entity = env.scene[asset_cfg.name]
    f = _heading_forward_xy(asset)
    v_base = torch.sum(asset.data.root_link_lin_vel_w[:, :2] * f, dim=-1)
    v_axle = torch.sum(asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2] * f.unsqueeze(1), dim=-1)
    s = torch.clamp(v_base.unsqueeze(1) - v_axle, min=-s_max, max=s_max) / s_max
    q = clearance_quality(env, sensor_name, height_sensor_name, h_gate, wheel_radius)
    fac = floor + (1.0 - floor) * q
    s = torch.clamp(s, min=0.0) * fac + torch.clamp(s, max=0.0)
    r = torch.clamp(torch.sum(s * _stance(env, sensor_name), dim=1) / 2.0, min=-1.0, max=1.0)
    return r * speed_gate(env, command_name, v0, v1)


def stance_leg_height(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    site_cfg: SceneEntityCfg,
    h0: float = 0.32,
    h1: float = 0.40,
    s_min: float = 1.0,
    v0: float = 3.2,
    v1: float = 4.2,
) -> torch.Tensor:
    """Hip-to-axle height of the grounded, back-sweeping legs:
    ``sum_legs stance * sweeping * clip((h - h0) / (h1 - h0), 0, 1) / 2``, clamped
    at 1, times :func:`speed_gate`. ``h`` is the height of the thigh joint over
    its wheel axle (world z); ``sweeping`` = the hub moving back relative to
    the base faster than ``s_min`` m/s, so rolling or standing tall earns 0.

    The lever of the stride: without slip a stance leg gives
    ``(h + R) * w_thigh`` on top of the wheel (:func:`wheel_spin_speed`), so
    every cm of ``h`` is +0.11 m/s at 11 rad/s. Speed3 ``model_500`` holds 7.59
    m/s with its stance thigh already at 60 % of no-load and on its power
    limit: more speed has to come from ``h``, not from the thigh rate. A
    straighter knee also lowers the knee torque per newton of load (knee
    offset from the hip-wheel line 0.154 m at the default pose, 0.098 m at the
    calf stop). The default stance is 0.354 m and the calf stop caps the leg at
    0.428 m; ``h1`` 0.40 keeps ~0.2 rad off the stop.

    ``asset_cfg.body_ids``: the four thigh links (their frame origin is the
    thigh joint); ``site_cfg.site_ids``: the axle sites; both FL, FR, RL, RR."""
    asset: Entity = env.scene[asset_cfg.name]
    hip_z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]     # [B, 4]
    axle_z = asset.data.site_pos_w[:, site_cfg.site_ids, 2]          # [B, 4]
    q = torch.clamp((hip_z - axle_z - h0) / max(h1 - h0, 1e-6), min=0.0, max=1.0)
    f = _heading_forward_xy(asset)
    v_base = torch.sum(asset.data.root_link_lin_vel_w[:, :2] * f, dim=-1)
    v_axle = torch.sum(asset.data.site_lin_vel_w[:, site_cfg.site_ids, :2] * f.unsqueeze(1), dim=-1)
    sweeping = ((v_base.unsqueeze(1) - v_axle) > s_min).float()
    r = torch.clamp(torch.sum(q * sweeping * _stance(env, sensor_name), dim=1) / 2.0, max=1.0)
    return r * speed_gate(env, command_name, v0, v1)


def touchdown_ahead_of_hip(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    site_cfg: SceneEntityCfg,
    wheel_ids: tuple[int, ...] = (0, 1),
    x_max: float = 0.02,
    x_scale: float = 0.05,
    max_excess: float = 2.0,
    v0: float = 3.2,
    v1: float = 4.2,
) -> torch.Tensor:
    """Per touchdown of the wheels ``wheel_ids`` (contact-sensor columns, FL FR
    RL RR = 0 1 2 3): how far the axle lands AHEAD of its hip (thigh joint)
    along the heading, beyond ``x_max``, in units of ``x_scale``, clamped at
    ``max_excess``; summed, times :func:`speed_gate`. Use with a negative weight.

    The first contact is seen at a policy step, up to one step after the real
    touchdown, while the stance sweeps the axle back at the stroke speed
    ``v_base - v_axle`` (4-4.5 m/s at 7.6 m/s: ~9 cm per 20 ms). The position
    is moved back to the touchdown instant with ``x + stroke * contact_time``.

    Why (repo ``docs/doc.md`` section 46): S3 500 lands its front wheels 7.5 cm
    ahead of the hip (rear: 3 cm behind). The front wheel's normal force then
    pitches the body nose-up (-1.7 m/s of leg sweep lost per front stance,
    -0.4 on the rear) and turns the front leg forward against its own sweep
    (the thigh, at 13 rad/s, has ~13 N.m left). Speed5 moved it to 5.8 cm
    and gained 0.34 m/s on front stances.

    ``asset_cfg.body_ids``: the thigh links and ``site_cfg.site_ids``: the axle
    sites of the SAME legs as ``wheel_ids``, in the same order."""
    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    ids = list(wheel_ids)
    f = _heading_forward_xy(asset)                                            # [B, 2]
    hip = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :2]               # [B, n, 2]
    axle = asset.data.site_pos_w[:, site_cfg.site_ids, :2]                    # [B, n, 2]
    x = torch.sum((axle - hip) * f.unsqueeze(1), dim=-1)                      # [B, n]
    v_base = torch.sum(asset.data.root_link_lin_vel_w[:, :2] * f, dim=-1)
    v_axle = torch.sum(asset.data.site_lin_vel_w[:, site_cfg.site_ids, :2] * f.unsqueeze(1), dim=-1)
    t_c = contact.data.current_contact_time
    assert t_c is not None
    x_td = x + (v_base.unsqueeze(1) - v_axle) * t_c[:, ids]
    exc = torch.clamp((x_td - x_max) / max(x_scale, 1e-6), min=0.0, max=max_excess)
    first = contact.compute_first_contact(env.step_dt)[:, ids].float()
    return torch.sum(exc * first, dim=1) * speed_gate(env, command_name, v0, v1)


def stance_pitch_up(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    wheel_ids: tuple[int, ...] = (0, 1),
    max_rate: float = 6.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    v0: float = 3.2,
    v1: float = 4.2,
) -> torch.Tensor:
    """Nose-up pitch rate of the base [rad/s] while any of the wheels
    ``wheel_ids`` is on the ground: ``clamp(-w_y, 0, max_rate)`` (base frame;
    ``w_y`` > 0 is nose down), times :func:`speed_gate`. Use with a negative
    weight.

    In stance a nose-up rotation of ``w`` moves the hub forward under the body
    by ``(h + R) w``, cancelling leg sweep. S3 500 at 7.7 m/s: ~3.7 rad/s
    nose-up during front stances (-1.7 m/s of stance speed), ~0.9 during rear
    stances (repo ``docs/doc.md`` section 46). The pitch has to come back over a
    stride; this asks for it in the air, where it costs nothing."""
    asset: Entity = env.scene[asset_cfg.name]
    up = torch.clamp(-asset.data.root_link_ang_vel_b[:, 1], min=0.0, max=max_rate)
    down = (_stance(env, sensor_name)[:, list(wheel_ids)].sum(dim=1) > 0.0).float()
    return up * down * speed_gate(env, command_name, v0, v1)


def trot_gait_cleared(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    height_sensor_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    std: float = 0.1,
    max_err: float = 0.2,
    overlap_tol: float = 0.05,
    h_gate: float = 0.04,
    floor: float = 0.0,
    wheel_radius: float = 0.086,
) -> torch.Tensor:
    """:func:`trot_gait` x ``floor + (1 - floor) * mean_wheels clip(last_clearance / h_gate, 0, 1)``.

    The contact sensor counts any lift as "air", so the timing-only trot
    reward was fully paid by a low swing. With ``floor`` 0 it pays only as far as
    the four wheels' last swings actually cleared ``h_gate``.
    """
    base = trot_gait(env, sensor_name, command_name, v0, v1, std, max_err, overlap_tol)
    q = clearance_quality(env, sensor_name, height_sensor_name, h_gate, wheel_radius)
    return base * (floor + (1.0 - floor) * q.mean(dim=1))


# ================= Sprint (ported from soumil tg-teacher-wip 274c757) =================
def wheel_brake(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    site_cfg: SceneEntityCfg,
    wheel_cfg: SceneEntityCfg,
    command_name: str,
    v0: float = 3.2,
    v1: float = 4.2,
    wheel_radius: float = 0.086,
    max_slip: float = 2.0,
    absolute_spin: bool = False,
) -> torch.Tensor:
    """Braking by skidding wheels, scaled by :func:`speed_gate`:
    ``sum_i |F_i| * clamp(v_axle_x - omega_i * R, 0, max_slip)``, the friction
    power [N m/s] lost by grounded wheels whose rim is slower than their axle.
    Clean rolling, over-spinning and a stance leg sweeping the axle backward
    without skid cost 0. On the evaluator's wheels (condim 6) a grounded wheel
    above ~3.4 m/s of hub speed always skids, so the cheaper options are a
    lighter, shorter contact, a wheel spun up to ground speed, or flight.
    Weight ~-1e-3 (|F| ~ 100 N, slip ~ 1 m/s).

    ``absolute_spin`` (default False = behaviour up to 16 Nov): with False,
    ``omega`` is the wheel JOINT speed, so a stance leg sweeping back at ``w``
    rad/s WITHOUT skid is still charged ``|F| * 0.086 w`` (the "always skids
    above 3.4 m/s" above is that error: the rim also gets the leg's rotation,
    :func:`wheel_spin_speed`). Set True in new tasks so only real skid costs."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[site_cfg.name]
    force = _wheel_contact_force_mag(env, sensor_name)  # [B, W]
    v_w = asset.data.site_lin_vel_w[:, site_cfg.site_ids, :]  # [B, W, 3]
    B, W, _ = v_w.shape
    quat = asset.data.root_link_quat_w.unsqueeze(1).expand(B, W, 4)
    v_b = quat_apply_inverse(quat.reshape(-1, 4), v_w.reshape(-1, 3)).view(B, W, 3)
    omega = wheel_spin_speed(asset, wheel_cfg, absolute=absolute_spin)  # [B, W]
    skid = torch.clamp(v_b[..., 0] - omega * wheel_radius, min=0.0, max=max_slip)
    return speed_gate(env, command_name, v0, v1) * (force * skid).sum(dim=1)


def sprint_speed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    cmd_min: float = 3.5,
    v_floor: float = 3.0,
    v_ceiling: float = 6.0,
    cap_at_command: bool = True,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Forward speed above ``v_floor`` [m/s], up to ``v_ceiling``, on envs
    commanded at least ``cmd_min``: every 0.1 m/s past the rolling limit pays
    linearly, whatever the exp tracking kernel thinks of the shortfall.
    ``cap_at_command`` (not in Soumil's version) stops paying above the command,
    so a 3.5 m/s command is not an invitation to sprint at 5."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    v = asset.data.root_link_lin_vel_b[:, 0]
    if cap_at_command:
        v = torch.minimum(v, cmd)
    return (cmd >= cmd_min).float() * torch.clamp(v - v_floor, min=0.0, max=v_ceiling - v_floor)


# ================= Sprint2: command precision =================
def overspeed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    ratio: float = 1.02,
    cmd_min: float = 0.5,
    max_excess: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``clamp(v_x - ratio * cmd_x, 0, max_excess)^2`` on forward commands of at
    least ``cmd_min`` m/s: running faster than asked. The exp tracking kernels
    are wide at speed (std 0.4 |cmd|) and ``directional_progress`` paid up to
    1.05x the command, so gait_sprint model_700 ran 5-18 % over every command
    (2.0 -> 2.33, 4.0 -> 4.59, 5.5 -> 5.79). Use with a negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    v = asset.data.root_link_lin_vel_b[:, 0]
    excess = torch.clamp(v - ratio * cmd, min=0.0, max=max_excess)
    return (cmd >= cmd_min).float() * excess.square()


def lateral_velocity_error_l2(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``(v_y - cmd_y)^2`` in the base frame: sideways slip / drift that the
    command did not ask for. Wrap in :func:`speed_gated` to price it only while
    running (gait_sprint model_700 drifted up to 0.96 m over 100 m of 10 cm
    bumps). Use with a negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 1]
    return (asset.data.root_link_lin_vel_b[:, 1] - cmd).square()



# --------------------------------------------------------------------------- #
# Sprint4: past 6 m/s with longer strides, inside the motor limits            #
# --------------------------------------------------------------------------- #

def touchdown_cycle_excess(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    f_max: float = 4.2,
    min_air: float = 0.02,
    v0: float = 3.0,
    v1: float = 3.5,
) -> torch.Tensor:
    """Per touchdown, how much shorter the stride just finished was than
    ``1 / f_max``: ``clamp((T_min - T) / T_min, 0, 1)`` with ``T`` = the air time
    that just ended + the stance before it (the contact sensor's
    ``last_air_time + last_contact_time``), summed over wheels, ``/ step_dt``
    (so the weight is a cost per short stride, like
    :func:`wheel_touchdown_rate`), times :func:`speed_gate`.

    gait_sprint3 model_1500 strides at 5.1 Hz per wheel at 5.8 m/s with ~35 ms
    stances (under two policy steps) and its calves at 85 % of their no-load
    speed in swing: the cadence regime. Above ~3 m/s the fast legged robots
    run at 3-4 Hz and gain speed from stride length (Walk These Ways, CPG-RL,
    HOUND). Air runs shorter than ``min_air`` are contact flicker, not strides.
    Use with a negative weight."""
    sensor: ContactSensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt)
    d = sensor.data
    cycle = d.last_air_time + d.last_contact_time
    t_min = 1.0 / f_max
    short = torch.clamp((t_min - cycle) / t_min, min=0.0, max=1.0)
    real = first & (d.last_air_time > min_air) & (d.last_contact_time > 0.0)
    rate = torch.where(real, short, torch.zeros_like(short)).sum(dim=1) / env.step_dt
    return rate * speed_gate(env, command_name, v0, v1)


def leg_torque_saturation(
    env: "ManagerBasedRlEnv",
    command_name: str,
    cmd_min: float = 3.5,
    cruise_frac: float = 0.8,
    tol: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Share of the ``asset_cfg`` (leg) joints whose delivered torque sits within
    ``tol`` x the torque cap of their DC motor's torque-speed limit
    (``dc_motor_clip``: ``sat (+-1 - qd / v_nl)`` bounded by the cap), read from
    each actuator's own per-env ``saturation_effort`` / ``velocity_limit_motor``
    / ``force_limit`` (so motor-strength randomisation is respected).

    Only while cruising: commanded ``>= cmd_min`` and ``v_x >= cruise_frac x cmd``,
    so the launch, which needs full torque, stays free. The proxy's hardware
    audit reads the same thing (``leg_sat_frac_max``: 0.26-0.33 for gait_sprint3
    1100 / 1500, target <= 0.2). In [0, 1]; use with a negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator
    vel = asset.data.joint_vel
    sat = torch.zeros_like(vel, dtype=torch.bool)
    for a in asset.actuators:
        se = getattr(a, "saturation_effort", None)
        vl = getattr(a, "velocity_limit_motor", None)
        fl = getattr(a, "force_limit", None)
        if se is None or vl is None or fl is None:
            continue
        ids = a.target_ids
        v, t = vel[:, ids], tau[:, ids]
        top = torch.clamp(se * (1.0 - v / vl), max=fl)
        bot = torch.clamp(se * (-1.0 - v / vl), min=-fl)
        band = tol * fl
        sat[:, ids] = (t >= top - band) | (t <= bot + band)
    frac = sat[:, asset_cfg.joint_ids].float().mean(dim=1)
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    cruising = (cmd >= cmd_min) & (vx >= cruise_frac * cmd)
    return frac * cruising.float()


def adaptive_state(env: "ManagerBasedRlEnv", key: str) -> dict:
    """Shared state of one adaptively weighted term (:func:`adaptive_scaled`
    writes the running mean of its raw value, the ``adaptive_penalty_weights``
    curriculum reads it and sets ``mult``)."""
    store = getattr(env, "_xt_adapt", None)
    if store is None:
        store = {}
        env._xt_adapt = store
    if key not in store:
        store[key] = {"sum": torch.zeros((), device=env.device), "cnt": 0, "mult": 1.0,
                      "dual": 1.0, "ref": None, "rate": float("nan"), "last": 0}
    return store[key]


def adaptive_scaled(
    env: "ManagerBasedRlEnv",
    _ainner: str,
    _akey: str,
    **inner_params,
) -> torch.Tensor:
    """``inner(env, **inner_params) * mult``, where ``mult`` is set by the
    ``adaptive_penalty_weights`` curriculum (a phase ramp times a dual-ascent
    multiplier, Lagrangian style) and the running mean of the raw value is
    handed back to it. ``_ainner`` is a dotted path (it may itself be
    :func:`speed_gated` with its own ``_inner``). No termination, so unlike CaT
    it never cuts the value of launching (CaT caused the stall band twice:
    CHANGES §9, §10)."""
    fn = _SPEED_RELAXED_INNER.get(_ainner)
    if fn is None:
        mod, name = _ainner.rsplit(".", 1)
        fn = getattr(importlib.import_module(mod), name)
        _SPEED_RELAXED_INNER[_ainner] = fn
    val = fn(env, **inner_params)
    st = adaptive_state(env, _akey)
    st["sum"] = st["sum"] + val.detach().mean()
    st["cnt"] += 1
    return val * float(st["mult"])


# --------------------------------------------------------------------------- #
# gait_sprint5: hardware-safe, clean gait 4-7 m/s (project doc sprint5-plan.md)
# --------------------------------------------------------------------------- #
_WHEEL_BODIES = ("FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel")


def wheel_clearance(
    env: "ManagerBasedRlEnv",
    wheel_radius: float = 0.086,
    margin: float = 0.06,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=_WHEEL_BODIES, preserve_order=True),
) -> torch.Tensor:
    """``sum over wheel pairs relu(2 r + margin - d)`` [m], ``d`` = distance
    between the two wheel centres (linear, so a weight of -30 costs ~0.9 per
    second 3 cm inside the margin and ~1.8 per second at contact).

    Eval v3 on gait_sprint4 model_300: the front and rear wheels on one side
    pass 7.3 cm apart with no action latency, 3.5 cm at 10 ms and touch from
    20 ms on (9 of 12 randomised field dashes). ``self_collision`` only charges
    the contact itself, so nothing kept the gait away from the edge. This
    charges the approach: zero while the rims are more than ``margin`` apart.
    Speed-independent; use with a negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    p = asset.data.body_link_pos_w[:, asset_cfg.body_ids]          # [B, 4, 3]
    d = torch.cdist(p, p)                                            # [B, 4, 4]
    lim = 2.0 * wheel_radius + margin
    iu = torch.triu_indices(p.shape[1], p.shape[1], offset=1, device=p.device)
    gap = torch.clamp(lim - d[:, iu[0], iu[1]], min=0.0)
    return torch.sum(gap, dim=1)


def touchdown_bounce(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    air_min: float = 0.010,
    air_max: float = 0.040,
    v0: float = 3.5,
    v1: float = 4.0,
) -> torch.Tensor:
    """Per touchdown, 1 if the air run that just ended was ``air_min..air_max``
    seconds long: the wheel left the ground and came straight back, a landing
    bounce. Summed over wheels, ``/ step_dt`` (a cost per event, like
    :func:`touchdown_cycle_excess`), times :func:`speed_gate`.

    Eval v3 (counted from 1 kHz contacts): bounce share 0.31-0.45 of the
    touchdowns at 3.5-5.5 m/s, none at 6-7 m/s (air runs 183-190 ms); the old
    "9 Hz" contact peak was the 2nd FFT harmonic. Air runs under ``air_min``
    are contact chatter. Use with a negative weight."""
    sensor: ContactSensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt)
    air = sensor.data.last_air_time
    hit = first & (air >= air_min) & (air < air_max)
    return hit.float().sum(dim=1) / env.step_dt * speed_gate(env, command_name, v0, v1)


def stride_regularity(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    min_air: float = 0.04,
    alpha: float = 0.2,
    v0: float = 4.0,
    v1: float = 4.5,
) -> torch.Tensor:
    """Per real touchdown (air run >= ``min_air``), ``|T - T_ema| / T_ema`` with
    ``T`` the stride just finished (``last_air_time + last_contact_time``) and
    ``T_ema`` that wheel's running mean (rate ``alpha``, kept on the env as
    ``_xt_stride_ema``). Summed over wheels, ``/ step_dt``, speed-gated.

    A periodic, repeatable stride without a phase input to the actor (the
    actor observations are frozen by the deploy contract): the reward-side
    counterpart of a CPG coordinator (literature review #8, #19), and the
    period-doubling / irregular strides the IRRL stability analysis flags
    (#4). Use with a negative weight."""
    sensor: ContactSensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt)
    d = sensor.data
    cycle = d.last_air_time + d.last_contact_time
    ema = getattr(env, "_xt_stride_ema", None)
    if ema is None or ema.shape != cycle.shape:
        ema = torch.zeros_like(cycle)
    real = first & (d.last_air_time >= min_air) & (d.last_contact_time > 0.0)
    known = ema > 0.0
    dev = torch.where(real & known, torch.abs(cycle - ema) / ema.clamp(min=1e-3), torch.zeros_like(cycle))
    new = torch.where(known, (1.0 - alpha) * ema + alpha * cycle, cycle)
    env._xt_stride_ema = torch.where(real, new, ema)
    return torch.clamp(dev, max=1.0).sum(dim=1) / env.step_dt * speed_gate(env, command_name, v0, v1)


def stride_regularity_reset(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None) -> None:
    """Event (``mode="reset"``): forget the stride means of the reset envs."""
    ema = getattr(env, "_xt_stride_ema", None)
    if ema is not None:
        if env_ids is None:
            ema.zero_()
        else:
            ema[env_ids] = 0.0


def leg_torque_balance(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v0: float = 3.5,
    v1: float = 4.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Spread of the load over the four legs: standard deviation across legs of
    each leg's mean ``|tau| / tau_cap`` over its ``asset_cfg`` joints (thigh and
    calf), speed-gated. HOUND's motor-operating-region work (literature review
    #15 / #29) distributes torque across the legs so no single motor saturates;
    eval v3 has the rear calves past their stop 12-23 % and leg saturation
    0.34-0.36 at 6-7 m/s. ``asset_cfg.joint_names`` must list the joints leg by
    leg (FL, FR, RL, RR), the same count per leg. Use with a negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.qfrc_actuator.abs()
    util = torch.zeros_like(tau)
    for a in asset.actuators:
        fl = getattr(a, "force_limit", None)
        if fl is None:
            continue
        ids = a.target_ids
        util[:, ids] = tau[:, ids] / torch.as_tensor(fl, device=tau.device).clamp(min=1e-6)
    sel = util[:, asset_cfg.joint_ids]
    u = sel.reshape(sel.shape[0], 4, -1).mean(dim=2)
    return u.std(dim=1) * speed_gate(env, command_name, v0, v1)


def stand_pose(
    env: "ManagerBasedRlEnv",
    command_name: str,
    cmd_max: float = 0.1,
    level_weight: float = 4.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """At (near) zero command: ``sum (q - q_default)^2`` over the ``asset_cfg``
    (leg) joints plus ``level_weight x |g_xy|^2``.

    README sec. 5: the robot is handed over zero-calibrated in INIT_STATE and the
    dash starts from standing. Eval v3 on gait_sprint4 model_300: 0.19 rad rms
    off ``default_joint_pos`` at rest (RL thigh -0.41 rad), which the existing
    ``joint_pos_penalty`` (-0.5) and ``stand_still`` (-0.5) leave in place. Use
    with a negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    still = (cmd[:, :3].abs().max(dim=1).values < cmd_max).float()
    dq = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    g = asset.data.projected_gravity_b[:, :2]
    return (torch.sum(dq * dq, dim=1) + level_weight * torch.sum(g * g, dim=1)) * still


def turn_outward_lean(
    env: "ManagerBasedRlEnv",
    command_name: str,
    wz_min: float = 0.15,
    v0: float = 3.5,
    v1: float = 4.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """In a turn at speed, how far the body leans OUT of the turn:
    ``relu(-sign(wz_target) * g_y)`` (``g_y`` = projected gravity, body frame;
    a left turn, ``wz > 0``, leaning right gives ``g_y < 0``), only while
    ``|yaw_target| > wz_min``, speed-gated.

    Lateral load transfer to the outer wheels is what tips a fast turn; the
    racing wheeled quadruped (literature review #5) uses the legs as active
    anti-roll. Eval v3: at 6.3 m/s model_300 turns at 0.22 of the command.
    Use with a negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    wz = _yaw_target(env, command_name)
    g_y = asset.data.projected_gravity_b[:, 1]
    turning = (wz.abs() > wz_min).float()
    return torch.clamp(-torch.sign(wz) * g_y, min=0.0) * turning * speed_gate(env, command_name, v0, v1)


# --------------------------------------------------------------------------- #
# gait_sprint6: one clean, hardware-safe gait 4-7 m/s (project doc sprint6-plan.md)
# --------------------------------------------------------------------------- #
def diag_pair_state(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v0: float = 3.5,
    v1: float = 4.0,
) -> torch.Tensor:
    """HOUND's gait reward (Shin et al., literature review #15): 1 while exactly
    one diagonal pair is on the ground and the other pair is in the air
    (FL+RR down and FR+RL up, or the reverse), else 0; speed-gated. Flight, a
    single wheel, a lateral or same-side pair and all four down earn nothing.

    Why not :func:`trot_gait`: at our timings (224 ms stride, ~35 ms stance,
    20 ms sampling) its timing kernel scores a flying trot 0.51, a rotary gallop
    0.38 and a 70 ms-stance gallop 0.57, so it pays long stances more than
    trotting; this discrete state is 1 in every trot stance and 0 in a gallop.
    HOUND's ablation: 6.0 m/s without it, 6.5 with (torque shared by the legs).
    Wheel order FL, FR, RL, RR. Use with a positive weight."""
    c = _stance(env, sensor_name) > 0.5
    a = c[:, 0] & c[:, 3] & ~c[:, 1] & ~c[:, 2]
    b = c[:, 1] & c[:, 2] & ~c[:, 0] & ~c[:, 3]
    return (a | b).float() * speed_gate(env, command_name, v0, v1)


def diag_contact_mismatch(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v0: float = 3.5,
    v1: float = 4.0,
) -> torch.Tensor:
    """``|c_FL - c_RR| + |c_FR - c_RL|`` (contact states, 0/1), speed-gated: a
    diagonal partner that is not in the same phase. 0 in any trot (flight
    included), ~0.6-1.3 on average in a gallop. Sprint5 model_1900's ladder:
    diagonal correlation 0.64 at 4 m/s, 0.15 at 7 m/s (one wheel at a time),
    roll sd 2 deg. Use with a negative weight."""
    c = _stance(env, sensor_name)
    m = (c[:, 0] - c[:, 3]).abs() + (c[:, 1] - c[:, 2]).abs()
    return m * speed_gate(env, command_name, v0, v1)


def stance_time_target(env: "ManagerBasedRlEnv", command_name: str, sweep: float = 0.18,
                       v_roll: float = 3.0, t_min: float = 0.045, t_max: float = 0.12) -> torch.Tensor:
    """``[B]`` target stance duration [s] at the commanded forward speed:
    ``clip(sweep / (v - v_roll), t_min, t_max)``. In stance the wheel rolls at
    most ~3.3 m/s, so the leg sweeps back at ``v - v_roll`` relative to the body;
    ``sweep`` is the stroke it can afford (wheel gap and calf stop). 120 ms at
    4 m/s, 90 at 5, 60 at 6, 45 at 7."""
    v = env.command_manager.get_command(command_name)[:, 0].abs()
    t = sweep / (v - v_roll).clamp(min=1e-3)
    return t.clamp(min=t_min, max=t_max)


def stance_duration(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    sweep: float = 0.18,
    v_roll: float = 3.0,
    t_min: float = 0.045,
    t_max: float = 0.12,
    min_air: float = 0.04,
    max_cost: float = 1.0,
    v0: float = 3.5,
    v1: float = 4.0,
) -> torch.Tensor:
    """Per real touchdown (air run >= ``min_air``), ``min(|ln(T_c / T*)|,
    max_cost)`` with ``T_c`` the stance before that flight (the contact sensor's
    ``last_contact_time``) and ``T*`` :func:`stance_time_target`. Summed over
    wheels, ``/ step_dt`` (a cost per stride, like :func:`touchdown_cycle_excess`),
    speed-gated.

    Sprint5 model_1900 uses one gait from 4 to 7 m/s: 31-38 ms stance (under two
    20 ms policy steps), ~190 ms air, 52 % flight. Such a stance is ballistic: a
    30 ms action delay is all of it, the wheel force peaks at ~2x what a 70 ms
    stance needs (leg saturation 0.5), and there is no ground time for a roll or
    yaw moment. Use with a negative weight."""
    sensor: ContactSensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt)
    d = sensor.data
    target = stance_time_target(env, command_name, sweep, v_roll, t_min, t_max).unsqueeze(1)
    real = first & (d.last_air_time >= min_air) & (d.last_contact_time > 0.0)
    err = torch.log(d.last_contact_time.clamp(min=1e-3) / target).abs().clamp(max=max_cost)
    cost = torch.where(real, err, torch.zeros_like(err)).sum(dim=1) / env.step_dt
    return cost * speed_gate(env, command_name, v0, v1)


def base_motion_run(
    env: "ManagerBasedRlEnv",
    command_name: str,
    w_vz: float = 0.8,
    w_rate: float = 0.2,
    v0: float = 3.5,
    v1: float = 4.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """HOUND's base-motion penalty: ``w_vz v_z^2 + w_rate (|w_x| + |w_y|)``
    (body frame), speed-gated. HOUND weighs it -4; ours at speed were
    ``body_vz_run`` -2 v_z^2 and ``body_rollpitch_run`` -0.05 |w_xy|^2, the
    latter too small to move the roll sd (2 deg at 6-7 m/s). The absolute rate
    keeps a pull on small roll oscillations that a square lets go. Use with a
    negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    vz = asset.data.root_link_lin_vel_b[:, 2]
    w = asset.data.root_link_ang_vel_b
    val = w_vz * vz.square() + w_rate * (w[:, 0].abs() + w[:, 1].abs())
    return val * speed_gate(env, command_name, v0, v1)


def touchdown_vz(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    max_vz: float = 2.0,
    v0: float = 3.5,
    v1: float = 4.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=_WHEEL_BODIES, preserve_order=True),
) -> torch.Tensor:
    """HOUND's contact-velocity penalty: per touchdown, the squared downward
    speed of the wheel centre on the policy step BEFORE contact
    (``min(max(-v_z, 0), max_vz)^2``, kept on the env as ``_xt_wheel_vz_prev``).
    Summed over wheels, ``/ step_dt`` (a cost per landing), speed-gated.

    A soft landing lowers the impact force, the peak leg torque and the landing
    bounce. ``soft_landing`` (-0.002) charges the force after the fact; this
    charges the approach. ``asset_cfg.body_names`` must be the wheels in the
    contact sensor's order (FL, FR, RL, RR). Use with a negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    vz = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, 2]
    prev = getattr(env, "_xt_wheel_vz_prev", None)
    if prev is None or prev.shape != vz.shape:
        prev = vz.clone()
    sensor: ContactSensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt)
    down = torch.clamp(-prev, min=0.0, max=max_vz).square()
    env._xt_wheel_vz_prev = vz.detach().clone()
    cost = torch.where(first, down, torch.zeros_like(down)).sum(dim=1) / env.step_dt
    return cost * speed_gate(env, command_name, v0, v1)


def touchdown_vz_reset(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None) -> None:
    """Event (``mode="reset"``): forget the pre-contact wheel speeds of the reset envs."""
    prev = getattr(env, "_xt_wheel_vz_prev", None)
    if prev is not None:
        if env_ids is None:
            prev.zero_()
        else:
            prev[env_ids] = 0.0


def calf_target_excess(
    env: "ManagerBasedRlEnv",
    limit: float = -0.90,
    max_excess: float = 0.25,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``sum clamp(q_target - limit, 0, max_excess)`` [rad] over the ``asset_cfg``
    (calf) joints: the PD TARGET past ``limit`` (extension side), whatever the
    joint reaches. Capped per joint: gait_sprint4 model_300 at 6 m/s commands
    ~0.9 rad of summed excess (targets around -0.67 rad pressing on the stop), so
    an uncapped penalty would dwarf every other term at first.

    Sprint5 trained with the calf stop at -0.94 rad (real -0.86) and the policy
    learned to rest the calf on it with a target further out; with the real stop
    the same target extends the calf to -0.86, past where training ever saw it,
    and the same-side wheels close in (gap 7.3 -> 1.9 cm, docs/doc.md §27.3).
    ``joint_end_stop`` only sees the angle. Use with a negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    tgt = asset.data.joint_pos_target[:, asset_cfg.joint_ids]
    return torch.clamp(tgt - limit, min=0.0, max=max_excess).sum(dim=1)


# --------------------------------------------------------------------------- #
# gait_sprint7: trot by touchdown events, heading on slopes (sprint7-plan.md)  #
# --------------------------------------------------------------------------- #
_DIAG_PARTNER = (3, 2, 1, 0)     # FL-RR, FR-RL
_SIDE_PARTNER = (2, 3, 0, 1)     # FL-RL, FR-RR
_LAT_PARTNER = (1, 0, 3, 2)      # FL-FR, RL-RR


def diag_touchdown_sync(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    tol: float = 0.015,
    other_weight: float = 1.0,
    v0: float = 3.5,
    v1: float = 4.0,
) -> torch.Tensor:
    """Per touchdown (a wheel's first contact within the last policy step):
    +1 if its DIAGONAL partner is on the ground and touched down within
    ``tol`` seconds of it (``|t_contact_i - t_contact_j| <= tol``),
    ``-other_weight`` for each same-side or lateral partner that did. Summed
    over wheels, ``/ step_dt`` (a pay per touchdown), speed-gated.

    Sprint6's ``diag_pair_state`` paid a STATE (exactly one diagonal pair down)
    sampled every 20 ms; with ~35 ms stances it saw both diagonal wheels down
    in ~15 % of the steps of a perfect trot (+0.27 / s live). Touchdowns are
    events the contact sensor times at the physics rate, so every stride is
    judged: a flying trot scores +1 per landing, a rotary gallop (partners
    ~55 ms apart) ~0, a pace or bound -1. Wheel order FL, FR, RL, RR. Use with
    a positive weight."""
    sensor: ContactSensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt)
    con = sensor.data.current_contact_time
    assert con is not None
    down = con > 0.0

    def sync(partner):
        p = list(partner)
        return down[:, p] & ((con - con[:, p]).abs() <= tol)

    score = sync(_DIAG_PARTNER).float() - other_weight * (sync(_SIDE_PARTNER).float()
                                                          + sync(_LAT_PARTNER).float())
    score = torch.where(first, score, torch.zeros_like(score))
    return score.sum(dim=1) / env.step_dt * speed_gate(env, command_name, v0, v1)


def heading_error_on_columns(
    env: "ManagerBasedRlEnv",
    command_name: str,
    columns: tuple[str, ...],
    max_err: float = 0.5,
    max_yaw_cmd: float = 0.35,
    v0: float = 2.0,
    v1: float = 3.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """The :func:`heading_hold` error (``|heading - integrated commanded
    heading|``, clipped), only while the robot is ON one of ``columns``
    (``command_name`` must be a ``TerrainTargetVelocityCommand``, which knows
    the column under the robot), on near-straight commands, speed-gated.

    Reads the reference ``heading_hold`` keeps on the env (``_xt_heading_ref``)
    and never updates it, so the ``heading_hold`` term must be active. Sprint
    test: every hardest-slope run turned across the 25 deg ridge (yaw up to
    -97 deg) and left the strip. Blind, the policy still sees which way the
    slope falls (projected gravity). Use with a negative weight."""
    ref = getattr(env, "_xt_heading_ref", None)
    if ref is None:
        return torch.zeros(env.num_envs, device=env.device)
    asset: Entity = env.scene[asset_cfg.name]
    yaw = asset.data.heading_w
    term = env.command_manager.get_term(command_name)
    term._resolve_grid()
    names = list(getattr(term, "col_names", []) or [])
    if not names:
        return torch.zeros(env.num_envs, device=env.device)
    col = term.current_column()
    on = torch.zeros_like(col, dtype=torch.bool)
    for name in columns:
        if name in names:
            on |= col == names.index(name)
    wz = env.command_manager.get_command(command_name)[:, 2]
    err = torch.atan2(torch.sin(yaw - ref), torch.cos(yaw - ref)).abs()
    gate = speed_gate(env, command_name, v0, v1)
    return torch.clamp(err, max=max_err) * (wz.abs() <= max_yaw_cmd).float() * on.float() * gate


# --------------------------------------------------------------------------- #
# gait_sprint8: speed as tracking, a per-second trot reward, launch, falls     #
# (project doc sprint8-plan.md)                                                #
# --------------------------------------------------------------------------- #
def track_lin_vel_x_fixed_exp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    k: float = 0.15,
    std_min: float = 0.2,
    std_max: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``exp(-(cmd_x - v_x)^2 / std^2)``, ``std = clip(k |cmd_x|, std_min, std_max)``,
    with a FIXED ``k``: unlike :func:`track_lin_vel_x_percmd_exp` it ignores the
    band-adaptive coefficient the speed curriculum publishes, which widened the
    kernel with the fleet's own error (sprint6: std 0.4 x cmd = 2.0 m/s at a
    5 m/s command, so a 0.5 m/s miss cost 6 % of the term and 4.5 ran at 5.07,
    5.0 at 5.53). At ``k`` 0.15 the same miss costs ~50 %. In [0, 1]."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    std = torch.clamp(k * cmd.abs(), std_min, std_max)
    err = cmd - asset.data.root_link_lin_vel_b[:, 0]
    return torch.exp(-torch.square(err / std))


def diag_touchdown_sync_rate(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    tol: float = 0.015,
    other_weight: float = 1.0,
    min_air: float = 0.04,
    max_period: float = 0.5,
    v0: float = 3.5,
    v1: float = 4.0,
) -> torch.Tensor:
    """:func:`diag_touchdown_sync` paid per SECOND of stride instead of per
    landing: each touchdown's +1 / -1 score is multiplied by the stride period
    that just ended (``last_air_time + last_contact_time``, clipped at
    ``max_period``), so a perfect trot earns ~1 per wheel per second whatever
    its cadence. The per-landing form paid more for more landings (4.3 Hz x
    0.06 x 4 wheels), a cadence incentive that opposes longer strides. Air runs
    shorter than ``min_air`` are contact flicker, not strides. Wheel order
    FL, FR, RL, RR. Use with a positive weight (weight w pays ~4w / s on a
    perfect trot)."""
    sensor: ContactSensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt)
    d = sensor.data
    con = d.current_contact_time
    assert con is not None and d.last_air_time is not None and d.last_contact_time is not None
    down = con > 0.0

    def sync(partner):
        p = list(partner)
        return down[:, p] & ((con - con[:, p]).abs() <= tol)

    score = sync(_DIAG_PARTNER).float() - other_weight * (sync(_SIDE_PARTNER).float()
                                                          + sync(_LAT_PARTNER).float())
    period = torch.clamp(d.last_air_time + d.last_contact_time, min=0.0, max=max_period)
    real = first & (d.last_air_time > min_air)
    score = torch.where(real, score * period, torch.zeros_like(score))
    return score.sum(dim=1) / env.step_dt * speed_gate(env, command_name, v0, v1)


def launch_transient(
    env: "ManagerBasedRlEnv",
    command_name: str,
    window_s: float = 3.0,
    cmd_min: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``|cmd_x - v_x|`` during the first ``window_s`` of an at-rest dash start
    (the launch window ``XTerraStrideVelocityCommand`` opens, read like
    :class:`launch_accel`), on forward commands of at least ``cmd_min``:
    the shortfall itself while launching, so every 0.1 s spent below the
    command costs (Arpit's ``track_lin_vel_x_transient``, SprintTrotStable).
    :class:`launch_accel` saturates at ``a_ref``; this one keeps paying until
    the command is reached. Zero outside the window and for command terms
    without a launch window. Use with a negative weight."""
    asset: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    left = getattr(term, "launch_time_left", None)
    if left is None:
        return torch.zeros(env.num_envs, device=env.device)
    total = float(getattr(term.cfg, "launch_window_s", 0.0))
    cmd = env.command_manager.get_command(command_name)[:, 0]
    active = (left > max(total - window_s, 0.0)) & (cmd >= cmd_min)
    short = (cmd - asset.data.root_link_lin_vel_b[:, 0]).abs()
    return short * active.float()


# --------------------------------------------------------------------------- #
# Robust7.7                                                                    #
# --------------------------------------------------------------------------- #
def lane_scaled(
    env: "ManagerBasedRlEnv",
    _linner: str,
    _lfracs: tuple[float, ...],
    _llanes: tuple[int, ...],
    _lscale: float,
    **inner_params,
) -> torch.Tensor:
    """``inner(env, **inner_params)`` times ``_lscale`` on the envs of the
    lanes ``_llanes`` (``domain_randomization.lane_index``), 1 elsewhere.
    Same ``_inner`` convention and resolver cache as :func:`speed_relaxed`
    (the ``_l`` prefix lets it wrap a term that is already wrapped)."""
    from .domain_randomization import lane_index

    fn = _SPEED_RELAXED_INNER.get(_linner)
    if fn is None:
        mod, name = _linner.rsplit(".", 1)
        fn = getattr(importlib.import_module(mod), name)
        _SPEED_RELAXED_INNER[_linner] = fn
    lane = lane_index(env, tuple(_lfracs))
    m = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for k in _llanes:
        m |= lane == int(k)
    scale = torch.where(m, torch.full((env.num_envs,), float(_lscale), device=env.device),
                        torch.ones(env.num_envs, device=env.device))
    return fn(env, **inner_params) * scale


def stall(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v_min: float = 0.5,
    ratio: float = 0.3,
    tau_s: float = 1.0,
    grace_s: float = 2.0,
) -> torch.Tensor:
    """1 while the robot is STUCK: commanded ``|v_xy| >= v_min``, more than
    ``grace_s`` into the episode, and the EMA (time constant ``tau_s``) of the
    body speed along the command below ``ratio`` x the commanded speed. The
    stall penalty of Chamorro et al. (ICRA 2024, blind stair climbing with
    wheeled-legged robots). The Speed6 checkpoint failed the gate's curb course
    at 1 m/s by stopping 0.4 m past one curb: no fall, so no term charged it.
    State: ``env._xt_stall_ema`` (reset with the episode)."""
    cmd = env.command_manager.get_command(command_name)[:, :2]
    cmd_n = torch.linalg.norm(cmd, dim=1)
    asset: Entity = env.scene["robot"]
    v = asset.data.root_link_lin_vel_b[:, :2]
    along = (v * cmd).sum(dim=1) / cmd_n.clamp(min=1e-3)
    ema = getattr(env, "_xt_stall_ema", None)
    if ema is None or ema.shape[0] != env.num_envs:
        ema = cmd_n.clone()
        env._xt_stall_ema = ema
    fresh = env.episode_length_buf <= 1
    a = min(env.step_dt / max(tau_s, 1e-3), 1.0)
    new = torch.where(fresh, cmd_n, (1.0 - a) * ema + a * along)
    env._xt_stall_ema = new
    t = env.episode_length_buf.float() * env.step_dt
    stuck = (cmd_n >= v_min) & (t > grace_s) & (new < ratio * cmd_n)
    return stuck.float()


# --------------------------------------------------------------------------- #
# Robust3                                                                      #
# --------------------------------------------------------------------------- #
def line_drift(
    env: "ManagerBasedRlEnv",
    command_name: str,
    wz_max: float = 0.05,
    v_min: float = 0.5,
    max_dist: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Lateral distance [m] of the trunk from the straight line it was asked to
    drive, clipped at ``max_dist``. Use with a negative weight.

    The line starts at the trunk's position when the command was (re)sampled,
    or when the command last stopped being straight, and points along the
    commanded direction ``atan2(vy, vx)`` in the trunk's heading at that time.
    Paid only on straight commands (``|wz| <= wz_max``, ``|v_xy| >= v_min``).
    The judge (16 Nov) confirmed the hidden sim has no heading control: an
    off-centre 10 kg payload made Robust7.7 circle with ``vx`` ~5.5 m/s and
    ~0 m along Deva's track. :func:`heading_hold` saturates at ``max_err`` and
    sees no sideways drift with the right heading; this one keeps growing.
    State: ``env._xt_line_p0`` / ``env._xt_line_dir`` ([B, 2], world)."""
    asset: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    p = asset.data.root_link_pos_w[:, :2]
    v_n = torch.linalg.norm(cmd[:, :2], dim=1)
    straight = (cmd[:, 2].abs() <= wz_max) & (v_n >= v_min)
    yaw = asset.data.heading_w + torch.atan2(cmd[:, 1], cmd[:, 0])
    d_now = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)
    p0 = getattr(env, "_xt_line_p0", None)
    d0 = getattr(env, "_xt_line_dir", None)
    if p0 is None or p0.shape[0] != env.num_envs:
        p0, d0 = p.clone(), d_now.clone()
    fresh = (env.episode_length_buf <= 1) | ~straight
    since = getattr(term, "time_since_resample", None)
    if since is not None:
        fresh = fresh | (since <= env.step_dt * 0.5)
    f = fresh.unsqueeze(1)
    p0 = torch.where(f, p, p0)
    d0 = torch.where(f, d_now, d0)
    env._xt_line_p0, env._xt_line_dir = p0, d0
    rel = p - p0
    lat = (rel[:, 0] * d0[:, 1] - rel[:, 1] * d0[:, 0]).abs()
    return torch.clamp(lat, max=max_dist) * straight.float()


# --------------------------------------------------------------------------- #
# Robust5                                                                      #
# --------------------------------------------------------------------------- #
class yaw_rate_bias:
    """``|EMA(w_z - w_z,cmd)|`` (time constant ``tau_s``) on straight commands
    (``|w_z,cmd| <= wz_max``, ``|v_xy,cmd| >= v_min``), clipped at ``max_err``.
    Use with a negative weight.

    Deva's C (10 kg, whole-robot COM at y +-7 cm): Robust3 / Robust4 run a
    steady +0.18 to +0.24 rad/s yaw rate from the gallop onset to the end of
    the dash and never correct it (docs/doc.md section 58). The stride's own
    yaw oscillation averages out of the EMA and costs ~nothing; a constant bias
    survives it and is charged LINEARLY, so a 0.05 rad/s bias still costs a
    quarter of a 0.2 rad/s one (the exponential yaw-tracking kernels pay almost
    nothing below ~0.2). Same EMA pattern as :class:`roll_lowpass`."""

    def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRlEnv"):
        self.ema = torch.zeros(env.num_envs, device=env.device)
        self.alpha = min(1.0, env.step_dt / max(float(cfg.params.get("tau_s", 0.5)), 1e-6))

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.ema[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        command_name: str,
        tau_s: float = 0.5,
        wz_max: float = 0.05,
        v_min: float = 0.5,
        max_err: float = 1.0,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> torch.Tensor:
        del tau_s  # read at construction
        asset: Entity = env.scene[asset_cfg.name]
        cmd = env.command_manager.get_command(command_name)
        err = asset.data.root_link_ang_vel_b[:, 2] - cmd[:, 2]
        self.ema = (1.0 - self.alpha) * self.ema + self.alpha * err
        straight = (cmd[:, 2].abs() <= wz_max) & (torch.linalg.norm(cmd[:, :2], dim=1) >= v_min)
        return torch.clamp(self.ema.abs(), max=max_err) * straight.float()


# --------------------------------------------------------------------------- #
# HW (hardware-safe gait)                                                      #
# --------------------------------------------------------------------------- #
def no_wheel_down(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    v_min: float = 0.5,
) -> torch.Tensor:
    """1 while NO wheel touches the ground and the robot is commanded to move
    (``|v_xy,cmd| >= v_min``). Use with a negative weight.

    The stride3 gallop has no wheel down ~60 % of the time with ~37 ms stances
    (fewer than two policy steps): little steering authority (the off-centre
    10 kg yaw bias of docs/doc.md section 58 could not be trained away) and a
    fall risk on hardware. ``wheel_air_dwell`` is per wheel and fully relaxed
    above 3.5 m/s in the Speed / Robust line, so nothing charged a whole-robot
    flight phase at speed."""
    sensor: ContactSensor = env.scene[sensor_name]
    con = sensor.data.current_contact_time
    assert con is not None
    airborne = ~(con > 0.0).any(dim=1)
    cmd = env.command_manager.get_command(command_name)
    moving = torch.linalg.norm(cmd[:, :2], dim=1) >= v_min
    return (airborne & moving).float()
