"""Runner cfg for the ``highspeed_stride3_gait_sprint4`` task (see
``highspeed_stride3_gait_sprint4_env_cfg.py``).

The gait_sprint3 runner cfg (mirror-equivariant velocity-estimator actor, stock
``VelocityEstimatorPPO``, std cap 0.35 with unfreeze on load, entropy 0.001,
lr 1e-4) with 2500 iterations: phase A 0-800, phase B ramp 800-1200, held to
2500. ``num_steps_per_env`` must stay 24: the env cfg's phase schedule counts
env steps as iterations x 24.

Same networks: gait_sprint3 ``model_1500`` loads with ``--warm_start``.
Register with ``Dhav1wVelocityEstimatorRunner``.
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride3_gait_sprint3_rl_cfg import dhav1w_highspeed_stride3_gait_sprint3_ppo_runner_cfg
from .highspeed_stride3_gait_sprint4_env_cfg import _STEPS_PER_IT

_MAX_ITERATIONS = 2_500


def dhav1w_highspeed_stride3_gait_sprint4_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride3_gait_sprint3_ppo_runner_cfg())
    assert cfg.actor.mirror, "built for the mirror-equivariant actor"
    assert cfg.num_steps_per_env == _STEPS_PER_IT, cfg.num_steps_per_env
    cfg.max_iterations = _MAX_ITERATIONS
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_gait_sprint4"
    return cfg
