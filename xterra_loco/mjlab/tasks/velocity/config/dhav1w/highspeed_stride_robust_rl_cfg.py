"""Runner cfg for the ``highspeed_stride_robust`` task (see ``highspeed_stride_robust_env_cfg.py``).

The ``highspeed_stride_stability3`` runner cfg (velocity-estimator actor, std cap
0.5, mirror off) with the algorithm swapped for
:class:`xterra_loco.mjlab.rl.clearance_ppo.ClearanceVelocityEstimatorPPO`: the
same PPO plus the predictive wheel-clearance pass and the std unfreeze at load.
The actor and critic are unchanged, so a ``highspeed_stride_stability2``
checkpoint loads with ``--warm_start``. Register with
``Dhav1wVelocityEstimatorRunner``.
"""

import copy
import dataclasses
from dataclasses import dataclass

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import VelocityEstimatorPpoCfg

from .highspeed_stride_stability3_rl_cfg import dhav1w_highspeed_stride_stability3_ppo_runner_cfg

# README stance (deploy.yaml default_joint_pos): hip, thigh, calf for FL, FR, RL, RR.
_DEFAULT_LEG_POS = (
    0.0, 0.65, -1.44,
    0.0, 0.65, -1.44,
    0.0, 0.87, -1.37528,
    0.0, 0.87, -1.37528,
)


@dataclass
class ClearancePpoCfg(VelocityEstimatorPpoCfg):
    """PPO cfg for :class:`xterra_loco.mjlab.rl.clearance_ppo.ClearanceVelocityEstimatorPPO`."""

    clearance_weight: float = 10.0
    clearance_learning_rate: float = 1.0e-4
    clearance_margin: float = 0.03
    """Required wheel-surface gap [m]; d_min = 2 x 0.086 + margin."""
    clearance_lookahead_s: float = 0.06
    """Latency (up to 40 ms) + one 20 ms policy step."""
    clearance_history_frames: int = 6
    clearance_kp: float = 40.0
    clearance_kd: float = 1.0
    clearance_default_leg_pos: tuple[float, ...] = _DEFAULT_LEG_POS
    unfreeze_std: bool = True
    class_name: str = "xterra_loco.mjlab.rl.clearance_ppo:ClearanceVelocityEstimatorPPO"


def dhav1w_highspeed_stride_robust_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride_stability3_ppo_runner_cfg())
    base = cfg.algorithm
    cfg.algorithm = ClearancePpoCfg(
        **{f.name: getattr(base, f.name)
           for f in dataclasses.fields(VelocityEstimatorPpoCfg) if f.name != "class_name"}
    )
    cfg.max_iterations = 4_000
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride_robust"
    return cfg
