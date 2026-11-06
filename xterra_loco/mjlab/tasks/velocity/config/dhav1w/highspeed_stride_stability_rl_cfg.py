"""Runner cfg for the ``highspeed_stride_stability`` task (see ``highspeed_stride_stability_env_cfg.py``).

The ``highspeed_stride2`` runner cfg unchanged (velocity-estimator actor, std cap
0.5, mirror off, entropy 0.008) apart from the experiment name and a longer run,
so a ``highspeed_stride2`` checkpoint loads with ``--warm_start``. Register with
``Dhav1wVelocityEstimatorRunner``.
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride2_rl_cfg import dhav1w_highspeed_stride2_ppo_runner_cfg


def dhav1w_highspeed_stride_stability_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride2_ppo_runner_cfg())
    cfg.max_iterations = 6_000
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride_stability"
    return cfg
