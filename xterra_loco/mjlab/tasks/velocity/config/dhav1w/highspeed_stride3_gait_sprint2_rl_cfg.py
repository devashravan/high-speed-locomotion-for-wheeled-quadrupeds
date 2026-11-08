"""Runner cfg for the ``highspeed_stride3_gait_sprint2`` task (see
``highspeed_stride3_gait_sprint2_env_cfg.py``).

The gait-mirror runner cfg (mirror-equivariant velocity-estimator actor, stock
``VelocityEstimatorPPO``: no CaT) with:

A4. Lower exploration once the gait exists: action std cap 0.5 -> 0.35, entropy
    0.003 -> 0.001 (Soumil Stage 8 / Sprint2; gait_sprint sat at the 0.5 cap
    with 30-50 % training falls and checkpoints swinging 0.2-0.3 m/s).
P.  lr 1e-4 at the start (fresh Adam on a warm start), 1500 iterations.

Same networks: gait_sprint ``model_700`` loads with ``--warm_start`` (CaT kept
no extra state). The warm-started std (~0.5) is clamped to the new cap.
Register with ``Dhav1wVelocityEstimatorRunner``.
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import VelocityEstimatorPpoCfg

from .highspeed_stride3_gait_rl_cfg import dhav1w_highspeed_stride3_gait_mirror_ppo_runner_cfg

_STD_CAP = 0.35
_ENTROPY = 0.001
_LEARNING_RATE = 1.0e-4
_MAX_ITERATIONS = 1_500


def dhav1w_highspeed_stride3_gait_sprint2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride3_gait_mirror_ppo_runner_cfg())
    assert cfg.actor.mirror, "built for the mirror-equivariant actor"
    assert type(cfg.algorithm) is VelocityEstimatorPpoCfg, type(cfg.algorithm)
    lo, hi = cfg.actor.distribution_cfg["std_range"]
    assert hi == 0.5, cfg.actor.distribution_cfg
    cfg.actor.distribution_cfg = {**cfg.actor.distribution_cfg, "std_range": (lo, _STD_CAP)}
    cfg.algorithm.entropy_coef = _ENTROPY
    cfg.algorithm.learning_rate = _LEARNING_RATE
    cfg.max_iterations = _MAX_ITERATIONS
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_gait_sprint2"
    return cfg
