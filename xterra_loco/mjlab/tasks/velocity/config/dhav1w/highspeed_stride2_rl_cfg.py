"""Runner cfg for the ``highspeed_stride2`` task (see ``highspeed_stride2_env_cfg.py``).

The ``highspeed_stride`` warm runner cfg unchanged (velocity-estimator actor,
std cap 0.5, mirror off, entropy 0.008) apart from the experiment name, so a
``highspeed_stride_warm`` checkpoint loads with ``--warm_start``. Register with
``Dhav1wVelocityEstimatorRunner``.
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride_rl_cfg import dhav1w_highspeed_stride_warm_ppo_runner_cfg


def dhav1w_highspeed_stride2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride_warm_ppo_runner_cfg())
    cfg.max_iterations = 4_000
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride2"
    return cfg
