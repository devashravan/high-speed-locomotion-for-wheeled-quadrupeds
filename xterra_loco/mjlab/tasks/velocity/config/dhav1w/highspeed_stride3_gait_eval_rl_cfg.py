"""Runner cfg for the ``highspeed_stride3_gait_eval`` task (see
``highspeed_stride3_gait_eval_env_cfg.py``).

:func:`.highspeed_stride3_gait_rl_cfg.dhav1w_highspeed_stride3_gait_mirror_ppo_runner_cfg`
(mirror-equivariant velocity-estimator actor, std cap 0.5, entropy 0.003) with:

P1. ``CaTVelocityEstimatorPPO`` (``rl/cat_ppo.py``): the same PPO + estimator
    pass, plus CaT soft terminations read from the env's ``cat`` group.
P2. ``learning_rate`` 1e-3 -> 1e-4 at the start (the adaptive-KL schedule still
    moves it). A warm start has a fresh Adam state, and the physics change makes
    the first updates large; Soumil saw three updates at 1e-3 take model_9799
    from 5.3 to 2.7 m/s, 1e-4 kept it.
P3. 3000 iterations.

Same networks, so gait mirror ``model_1999`` loads with ``--warm_start``.
Register with ``Dhav1wVelocityEstimatorRunner``.
"""

import copy
import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import CaTVelocityEstimatorPpoCfg, VelocityEstimatorPpoCfg

from .highspeed_stride3_gait_eval_env_cfg import CAT_GROUP
from .highspeed_stride3_gait_rl_cfg import dhav1w_highspeed_stride3_gait_mirror_ppo_runner_cfg

_LEARNING_RATE = 1.0e-4
_MAX_ITERATIONS = 3_000


def dhav1w_highspeed_stride3_gait_eval_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride3_gait_mirror_ppo_runner_cfg())
    assert cfg.actor.mirror, "built for the mirror-equivariant actor"
    base = cfg.algorithm
    assert type(base) is VelocityEstimatorPpoCfg, type(base)
    cfg.algorithm = CaTVelocityEstimatorPpoCfg(
        **{f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.name != "class_name"},
        cat_group=CAT_GROUP,
    )
    cfg.algorithm.learning_rate = _LEARNING_RATE
    cfg.max_iterations = _MAX_ITERATIONS
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_gait_eval"
    return cfg
