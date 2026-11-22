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
    estimator_target_group: str = "estimator_target"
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


@dataclass
class SymmetricVelocityEstimatorPpoCfg(VelocityEstimatorPpoCfg):
    """PPO cfg for :class:`xterra_loco.mjlab.rl.symmetric_ppo.SymmetricVelocityEstimatorPPO`:
    rsl-rl symmetry (mirror loss, then data augmentation) on a staged schedule."""

    symmetry_cfg: dict | None = None
    """rsl-rl ``Symmetry`` kwargs (``data_augmentation_func``); the flags and the
    coefficient are set every update by the schedule below."""
    mirror_loss_coeff_max: float = 0.5
    mirror_loss_ramp: int = 200
    augment_start: int = 300
    mirror_loss_coeff_hold: float = 0.1
    class_name: str = "xterra_loco.mjlab.rl.symmetric_ppo:SymmetricVelocityEstimatorPPO"


@dataclass
class CaTSymmetricVelocityEstimatorPpoCfg(SymmetricVelocityEstimatorPpoCfg):
    """PPO cfg for :class:`xterra_loco.mjlab.rl.cat_ppo.CaTSymmetricVelocityEstimatorPPO`:
    the staged symmetry PPO + Constraints-as-Terminations soft terminations."""

    cat_group: str = "cat"
    """Observation group holding the per-step termination probability."""
    class_name: str = "xterra_loco.mjlab.rl.cat_ppo:CaTSymmetricVelocityEstimatorPPO"


@dataclass
class CaTVelocityEstimatorPpoCfg(VelocityEstimatorPpoCfg):
    """PPO cfg for :class:`xterra_loco.mjlab.rl.cat_ppo.CaTVelocityEstimatorPPO`:
    the velocity-estimator PPO (mirror-equivariant actor) + Constraints-as-Terminations."""

    cat_group: str = "cat"
    """Observation group holding the per-step termination probability."""
    class_name: str = "xterra_loco.mjlab.rl.cat_ppo:CaTVelocityEstimatorPPO"


@dataclass
class AnchoredCaTVelocityEstimatorPpoCfg(CaTVelocityEstimatorPpoCfg):
    """PPO cfg for :class:`xterra_loco.mjlab.rl.anchor_ppo.AnchoredCaTVelocityEstimatorPPO`:
    the CaT velocity-estimator PPO + a frozen-teacher anchor on the env's
    ``anchor_group`` mask (Robust7.7)."""

    anchor_group: str = "anchor"
    """Observation group holding the per-step anchor mask."""
    anchor_beta: float = 1.0
    anchor_beta_min: float = 0.1
    anchor_decay_updates: int = 500
    anchor_std_floor: float = 0.05
    class_name: str = "xterra_loco.mjlab.rl.anchor_ppo:AnchoredCaTVelocityEstimatorPPO"


# --- Payload head on the velocity estimator (Run 1, 20 Nov) -------------------
@dataclass
class PayloadEstimatorModelCfg(VelocityEstimatorModelCfg):
    """Actor cfg for :class:`xterra_loco.mjlab.rl.payload_estimator.PayloadEstimatorMLPModel`:
    the velocity-estimator actor whose estimator also outputs the payload
    (mass, whole-robot COM x / y; label ``payload_estimator_label``)."""

    payload_dim: int = 3
    """Extra estimator outputs appended after (vx, vy, vz): mass, COM x, COM y."""
    class_name: str = "xterra_loco.mjlab.rl.payload_estimator:PayloadEstimatorMLPModel"


@dataclass
class AnchoredCaTPayloadEstimatorPpoCfg(AnchoredCaTVelocityEstimatorPpoCfg):
    """PPO cfg for :class:`xterra_loco.mjlab.rl.payload_estimator_ppo.AnchoredCaTPayloadEstimatorPPO`:
    Robust3's algorithm, plus the estimator loss logged per part (velocity / payload)."""

    class_name: str = "xterra_loco.mjlab.rl.payload_estimator_ppo:AnchoredCaTPayloadEstimatorPPO"
