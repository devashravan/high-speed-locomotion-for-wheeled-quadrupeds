"""Config dataclasses for the xTerra models and algorithms (mirrors ``mjlab/rl/config.py``).

Every field is passed to the class named by ``class_name`` as a keyword
argument, and lands in ``agent.yaml``, which is how the architecture is rebuilt.
"""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.rl import RslRlModelCfg, RslRlPpoAlgorithmCfg


# --- VPIES without scaffold (Ma et al., RA-L 2026) ---------------------------
# Sizes are Table I unless marked "not in paper".
@dataclass
class VpiesActorCfg(RslRlModelCfg):
    class_name: str = "xterra_loco.mjlab.rl.arch.split_arch.vpies:VpiesActor"
    # Actor obs layout: per-frame term widths, in the env's term order.
    term_dims: tuple[int, ...] = (3, 3, 3, 16, 16, 16, 3)
    history_long: int = 50  # W_l
    history_short: int = 5  # W_s
    short_hidden_dims: tuple[int, ...] = (128,)  # short encoder [128, 64]
    short_out_dim: int = 64
    long_frame_hidden_dims: tuple[int, ...] = (64,)  # per-frame MLP -> 32 ch (not in paper)
    long_channels: int = 32
    long_kernels: tuple[int, ...] = (8, 5, 5)
    long_strides: tuple[int, ...] = (4, 1, 1)
    long_out_dim: int = 64  # d_l (not in paper)
    est_hidden_dims: tuple[int, ...] = (128, 64, 32)  # velocity estimator
    mirror: bool = False
    """Left/right mirror-equivariant mean action (velocity_estimator.mirror_maps)."""


@dataclass
class WheelFFVpiesActorCfg(VpiesActorCfg):
    """VPIES actor + skid-steer wheel feed-forward (``rl/wheel_ff_vpies.py``).

    Defaults are the DHAV-1W values (``dhav1w_constants``); the runner cfg
    function fills them from there.
    """

    class_name: str = "xterra_loco.mjlab.rl.arch.split_arch.wheel_ff_vpies:WheelFFVpiesActor"
    wheel_ff_gain: float = 1.0
    """Fixed blend of the feed-forward (not ramped: the model trains from scratch)."""
    wheel_half_track: float = 0.1976
    """Lateral trunk-centre-to-wheel distance d (m)."""
    wheel_radius: float = 0.086
    """Wheel radius R (m)."""
    wheel_action_scale: float = 5.0
    """Wheel action scale (rad/s per action unit) of the env's wheel action term."""
    wheel_ff_max_speed: float = 40.0
    """Clamp on the nominal wheel speed (rad/s): the speed the wheel can reach."""
    wheel_ff_window: int = 25
    """Newest command frames averaged into the feed-forward (25 = 0.5 s ramp on a step)."""
    wheel_ff_total_max_speed: float = 45.0
    """Clamp on the compensated wheel target (rad/s): the no-load speed / wheel clip."""
    wheel_ff_kd: float = 0.5
    """Gain of the wheel's velocity loop (N m s/rad); the compensation torques are divided by it."""
    wheel_ff_roll_torque: float = 0.0
    """Torque a rolling wheel needs at any speed (N m): joint friction + rolling resistance. 0 = off."""
    wheel_ff_roll_damping: float = 0.0
    """Speed-proportional rolling torque (N m s/rad): the wheel joint damping. 0 = off."""
    wheel_ff_fade_speed: float = 1.0
    """Wheel speed (rad/s) below which the rolling compensation fades to 0, so a zero command stays 0."""
    wheel_ff_turn_torque: float = 0.0
    """Extra wheel torque (N m, opposite on left and right) for skid-steer turning. 0 = off."""
    wheel_ff_turn_wz_ref: float = 0.5
    """Yaw command (rad/s) at which the turn torque reaches tanh(1) = 76 % of its value."""


@dataclass
class SplitVpiesActorCfg(WheelFFVpiesActorCfg):
    """Split-head VPIES: a leg head and a wheel head (``rl/split_vpies.py``).

    The wheel path is the VPIES encoders + body-velocity estimator + the wheel
    feed-forward fields above; the leg path has its own encoders and estimator.
    ``hidden_dims`` (inherited) sizes the leg head.
    """

    class_name: str = "xterra_loco.mjlab.rl.arch.split_arch.split_vpies:SplitVpiesActor"
    wheels_locked: bool = False
    """Stage 1: wheel outputs exactly 0 (no feed-forward, no noise), wheel path
    frozen, and the whole forward command goes to the legs."""
    split_cap: float = 34.0
    """Wheel share of the forward command (rad/s): v_wheels = sign(vx) min(|vx|, cap R)."""
    wheel_hidden_dims: tuple[int, ...] = (256, 128, 64)
    """Wheel head MLP."""
    leg_short_hidden_dims: tuple[int, ...] = (128,)
    leg_short_out_dim: int = 64
    leg_long_frame_hidden_dims: tuple[int, ...] = (64,)
    leg_long_channels: int = 32
    leg_long_out_dim: int = 64
    leg_est_hidden_dims: tuple[int, ...] = (128, 64, 32)
    leg_vel_target_group: str = "leg_vel_target"
    """Obs group with the leg estimator's label (vx - mean wheel speed x R, vy, vz)."""
    unlock_wheel_std: float = 0.2
    """Wheel action std set by the runner after a warm start with ``wheels_locked=False``."""
    wheel_target_max: float = 0.0
    """Soft limit on each wheel target, feed-forward + head residual (rad/s);
    0 = off. Identity up to ``wheel_target_knee``, then bends towards it."""
    wheel_target_knee: float = 0.0
    """Wheel target (rad/s) where the soft limit starts to bend."""


@dataclass
class SplitHeadActorCfg(RslRlModelCfg):
    """Split-head actor: leg estimator, leg head and wheel head, no encoders
    (``rl/split_head.py``). ``hidden_dims`` sizes the leg head.

    The wheel feed-forward fields are those of :class:`WheelFFVpiesActorCfg`;
    the runner cfg function fills them from there.
    """

    class_name: str = "xterra_loco.mjlab.rl.arch.split_arch.split_head:SplitHeadActor"
    hidden_dims: tuple[int, ...] = (256, 128, 64)
    term_dims: tuple[int, ...] = (3, 3, 3, 16, 16, 16, 3)
    """Actor obs layout: per-frame term widths (must be the dhav1w layout)."""
    history: int = 20
    """Frames in the env's actor history (the deploy contract's history length)."""
    est_history: int = 20
    """Newest frames the leg estimator reads."""
    leg_history: int = 5
    """Newest frames the leg head reads."""
    wheel_history: int = 3
    """Newest frames the wheel head reads."""
    est_hidden_dims: tuple[int, ...] = (128, 64)
    """Leg estimator MLP."""
    wheel_hidden_dims: tuple[int, ...] = (64, 32)
    """Wheel head MLP."""
    wheels_locked: bool = False
    """Stage 1: wheel outputs exactly 0 (no feed-forward, no noise), wheel head
    frozen, and the whole forward command goes to the legs."""
    split_cap: float = 32.0
    """Wheel share of the forward command (rad/s): v_wheels = sign(vx) min(|vx|, cap R)."""
    wheel_target_max: float = 0.0
    """Soft limit on each wheel target, feed-forward + head residual (rad/s);
    0 = off. Identity up to ``wheel_target_knee``, then bends towards it."""
    wheel_target_knee: float = 0.0
    """Wheel target (rad/s) where the soft limit starts to bend."""
    unlock_wheel_std: float | None = 0.2
    """Wheel action std set by the runner after a warm start with
    ``wheels_locked=False``; None keeps the donor's (a donor already trained
    with the wheels unlocked)."""
    joint_vel_obs_scale: float = 0.05
    """Scale of the actor's joint velocity term; the delivered speed undoes it."""
    leg_est_target_group: str = "leg_est_target"
    """Obs group with the estimator's regression labels (vx_leg, vy, h, g_x, g_y)."""
    wheel_contact_target_group: str = "wheel_contact_target"
    """Obs group with the estimator's contact labels (1 / 0, FL FR RL RR)."""
    mirror: bool = False
    """Left/right mirror-equivariant mean action (velocity_estimator.mirror_maps)."""
    wheel_ff_gain: float = 1.0
    wheel_half_track: float = 0.1976
    wheel_radius: float = 0.086
    wheel_action_scale: float = 5.0
    wheel_ff_max_speed: float = 40.0
    wheel_ff_window: int = 20
    wheel_ff_total_max_speed: float = 45.0
    wheel_ff_kd: float = 0.5
    wheel_ff_roll_torque: float = 0.0
    wheel_ff_roll_damping: float = 0.0
    wheel_ff_fade_speed: float = 1.0
    wheel_ff_turn_torque: float = 0.0
    wheel_ff_turn_wz_ref: float = 0.5


@dataclass
class VpiesPpoCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "xterra_loco.mjlab.rl.arch.split_arch.vpies_ppo:VpiesPPO"
    est_learning_rate: float = 1.0e-3


@dataclass
class SplitVpiesPpoCfg(VpiesPpoCfg):
    """VPIES PPO with the leg estimator trained next to the body estimator."""

    class_name: str = "xterra_loco.mjlab.rl.arch.split_arch.split_vpies_ppo:SplitVpiesPPO"
    leg_lr_scale: float = 1.0
    """PPO rate of the leg path (leg encoders and leg head) relative to the
    rest (wheel path, std, critic). 1 = one shared rate."""
    leg_std_floor: tuple[float, int, int] = (0.0, 0, 0)
    """(floor, hold_until, zero_at): minimum action std of the 12 leg dims,
    held at ``floor`` up to PPO update ``hold_until``, then lowered linearly
    to 0 at update ``zero_at`` (one update per iteration). floor 0 = off."""


@dataclass
class SplitHeadPpoCfg(SplitVpiesPpoCfg):
    """PPO for the split-head actor (``rl/split_head_ppo.py``): its leg
    estimator trained by its own Adam, plus the split VPIES PPO's per-path
    rate, std projection and leg std floor. ``leg_lr_scale`` scales the leg
    head only (the split head has no encoders)."""

    class_name: str = "xterra_loco.mjlab.rl.arch.split_arch.split_head_ppo:SplitHeadPPO"
    contact_loss_coef: float = 1.0
    """Weight of the contact BCE against the summed regression MSE."""


@dataclass
class YawBcSplitHeadPpoCfg(SplitHeadPpoCfg):
    """Split-head PPO plus behaviour cloning toward the warm-start donor fed a
    yaw-corrected command (``rl/yaw_bc_ppo.py``, ``rl/yaw_teacher.py``)."""

    class_name: str = "xterra_loco.mjlab.rl.arch.split_arch.yaw_bc_ppo:YawBcSplitHeadPPO"
    yaw_bc_gain: float = 4.0
    """Teacher: gain on the yaw-rate error (commanded minus measured)."""
    yaw_bc_window: int = 20
    """Teacher: frames averaged for the measured yaw rate."""
    yaw_bc_max_corr: float = 0.2
    """Teacher: cap on the yaw command correction (rad/s)."""
    yaw_bc_gyro_scale: float = 0.25
    """Scale of the actor's gyro term (deploy.yaml)."""
    bc_learning_rate: float = 1.0e-4
    """Adam rate of the BC pass (its own optimizer, after the PPO epochs)."""
    bc_blend_updates: int = 30
    """Updates over which the target blends from the donor to the teacher."""
    yaw_bc_uniform: bool = False
    """Teacher: one correction for all frames, from the newest ``yaw_bc_window``
    frames only (``YawCommandCorrection.uniform``)."""
    bc_only: bool = False
    """No PPO step: each update runs only the estimator pass and the BC pass."""


# --- Velocity estimator (concurrent body-velocity estimator, IROS 2025) -------
@dataclass
class VelocityEstimatorModelCfg(RslRlModelCfg):
    """Actor cfg for :class:`xterra_loco.mjlab.rl.arch.split_arch.velocity_estimator.VelocityEstimatorMLPModel`."""

    estimator_hidden_dims: tuple[int, ...] = (256, 128)
    estimator_activation: str = "elu"
    estimator_target_group: str = "vel_target"
    """Obs group holding the estimator's label (base linear velocity, base
    frame), the same group VPIES trains on."""
    wheel_ff: dict | None = None
    """Optional skid-steer wheel feed-forward (half_track, radius, scale,
    ramp_updates); columns come from velocity_estimator.ACTOR_TERMS."""
    mirror: bool = False
    """Left/right mirror-equivariant mean action (velocity_estimator.mirror_maps)."""
    class_name: str = "xterra_loco.mjlab.rl.arch.split_arch.velocity_estimator:VelocityEstimatorMLPModel"


@dataclass
class VelocityEstimatorPpoCfg(RslRlPpoAlgorithmCfg):
    """PPO cfg for :class:`xterra_loco.mjlab.rl.arch.split_arch.velocity_estimator_ppo.VelocityEstimatorPPO`."""

    estimator_learning_rate: float = 1.0e-3
    class_name: str = "xterra_loco.mjlab.rl.arch.split_arch.velocity_estimator_ppo:VelocityEstimatorPPO"
