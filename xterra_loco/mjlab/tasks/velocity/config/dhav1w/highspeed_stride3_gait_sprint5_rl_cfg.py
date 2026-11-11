"""Runner cfg for the ``highspeed_stride3_gait_sprint5`` task (see
``highspeed_stride3_gait_sprint5_env_cfg.py``).

The gait_sprint4 runner cfg (mirror-equivariant velocity-estimator actor, stock
``VelocityEstimatorPPO``, std cap 0.35 with unfreeze on load, entropy 0.001,
lr 1e-4) with 2000 iterations: every new term ramps in over 0-300 and is held.
``num_steps_per_env`` must stay 24 (the env cfg's schedule counts env steps as
iterations x 24).

Same networks: gait_sprint4 ``model_300`` loads with ``--warm_start``.
Train with ``--max_delay 6`` (0-30 ms action delay). Register with
``Dhav1wVelocityEstimatorRunner``.
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride3_gait_sprint4_rl_cfg import dhav1w_highspeed_stride3_gait_sprint4_ppo_runner_cfg
from .highspeed_stride3_gait_sprint5_env_cfg import _STEPS_PER_IT

_MAX_ITERATIONS = 2_000


def dhav1w_highspeed_stride3_gait_sprint5_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride3_gait_sprint4_ppo_runner_cfg())
    assert cfg.actor.mirror, "built for the mirror-equivariant actor"
    assert cfg.num_steps_per_env == _STEPS_PER_IT, cfg.num_steps_per_env
    cfg.max_iterations = _MAX_ITERATIONS
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_gait_sprint5"
    return cfg
