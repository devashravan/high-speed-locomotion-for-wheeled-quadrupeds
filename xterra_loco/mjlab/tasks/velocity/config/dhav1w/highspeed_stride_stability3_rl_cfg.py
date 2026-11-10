"""Runner cfg for the ``highspeed_stride_stability3`` task (see ``highspeed_stride_stability3_env_cfg.py``).

The ``highspeed_stride_stability2`` runner cfg unchanged apart from the
experiment name and 4000 iterations, so a ``highspeed_stride_stability2``
checkpoint loads with ``--warm_start``. Register with
``Dhav1wVelocityEstimatorRunner``.
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride_stability2_rl_cfg import dhav1w_highspeed_stride_stability2_ppo_runner_cfg


def dhav1w_highspeed_stride_stability3_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride_stability2_ppo_runner_cfg())
    cfg.max_iterations = 4_000
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride_stability3"
    return cfg
