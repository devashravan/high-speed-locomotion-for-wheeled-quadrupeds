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
    class_name: str = "xterra_loco.mjlab.rl.vpies:VpiesActor"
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

    class_name: str = "xterra_loco.mjlab.rl.wheel_ff_vpies:WheelFFVpiesActor"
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
class VpiesPpoCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "xterra_loco.mjlab.rl.vpies_ppo:VpiesPPO"
    est_learning_rate: float = 1.0e-3


# --- Velocity estimator (concurrent body-velocity estimator, IROS 2025) -------
@dataclass
class VelocityEstimatorModelCfg(RslRlModelCfg):
    """Actor cfg for :class:`xterra_loco.mjlab.rl.velocity_estimator.VelocityEstimatorMLPModel`."""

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
    class_name: str = "xterra_loco.mjlab.rl.velocity_estimator:VelocityEstimatorMLPModel"


@dataclass
class VelocityEstimatorPpoCfg(RslRlPpoAlgorithmCfg):
    """PPO cfg for :class:`xterra_loco.mjlab.rl.velocity_estimator_ppo.VelocityEstimatorPPO`."""

    estimator_learning_rate: float = 1.0e-3
    class_name: str = "xterra_loco.mjlab.rl.velocity_estimator_ppo:VelocityEstimatorPPO"
