"""Runner cfg for the ``highspeed_stride_stability2`` task (see ``highspeed_stride_stability2_env_cfg.py``).

The ``highspeed_stride_stability`` runner cfg unchanged apart from the experiment
name, so a ``highspeed_stride_stability`` checkpoint loads with ``--warm_start``.
Register with ``Dhav1wVelocityEstimatorRunner``.
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride_stability_rl_cfg import dhav1w_highspeed_stride_stability_ppo_runner_cfg


def dhav1w_highspeed_stride_stability2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride_stability_ppo_runner_cfg())
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride_stability2"
    return cfg
