"""Config dataclasses for the xTerra models and algorithms (mirrors ``mjlab/rl/config.py``).

Every field is passed to the class named by ``class_name`` as a keyword
argument, and lands in ``agent.yaml``, which is how the architecture is rebuilt.
"""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.rl import RslRlModelCfg, RslRlPpoAlgorithmCfg


# --- Velocity estimator (concurrent body-velocity estimator, IROS 2025) -------
@dataclass
class VelocityEstimatorModelCfg(RslRlModelCfg):
    """Actor cfg for :class:`xterra_loco.mjlab.rl.velocity_estimator.VelocityEstimatorMLPModel`."""

    estimator_hidden_dims: tuple[int, ...] = (256, 128)
    estimator_activation: str = "elu"
    estimator_target_group: str = "estimator_target"
    wheel_ff: dict | None = None
    """Optional skid-steer wheel feed-forward (half_track, radius, scale,
    ramp_updates); columns come from velocity_estimator.ACTOR_TERMS. With
    ``compensated: True`` it is Deva's torque-compensated, window-averaged
    target (``rl/wheel_feedforward.py``; keys window, roll_torque, turn_torque, ...)."""
    mirror: bool = False
    """Left/right mirror-equivariant mean action (velocity_estimator.mirror_maps)."""
    class_name: str = "xterra_loco.mjlab.rl.velocity_estimator:VelocityEstimatorMLPModel"


@dataclass
class VelocityEstimatorPpoCfg(RslRlPpoAlgorithmCfg):
    """PPO cfg for :class:`xterra_loco.mjlab.rl.velocity_estimator_ppo.VelocityEstimatorPPO`."""

    estimator_learning_rate: float = 1.0e-3
    project_std: bool = False
    """Clamp the std into ``std_range`` after every update (Arpit / Deva)."""
    wheel_action_ids: tuple[int, ...] = (3, 7, 11, 15)
    wheel_std_max: float | None = None
    """With ``project_std``: a lower cap for the wheel dims (None = range only)."""
    leg_std_max: float | None = None
    """With ``project_std``: a lower cap for the leg dims (None = range only)."""
    class_name: str = "xterra_loco.mjlab.rl.velocity_estimator_ppo:VelocityEstimatorPPO"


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
