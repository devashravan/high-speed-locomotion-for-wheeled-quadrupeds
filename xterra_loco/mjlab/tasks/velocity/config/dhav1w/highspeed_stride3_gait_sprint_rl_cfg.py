"""Runner cfg for the ``highspeed_stride3_gait_sprint`` task (see
``highspeed_stride3_gait_sprint_env_cfg.py``).

The gait-mirror runner cfg (mirror-equivariant velocity-estimator actor, std cap
0.5, entropy 0.003) with ``CaTVelocityEstimatorPPO`` reading the env's ``cat``
group, lr 1e-4 at the start (fresh Adam on a warm start plus a physics change),
2500 iterations. Same networks: gait mirror ``model_1999`` loads with
``--warm_start``. Register with ``Dhav1wVelocityEstimatorRunner``.
"""

import copy
import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import CaTVelocityEstimatorPpoCfg, VelocityEstimatorPpoCfg

from .highspeed_stride3_gait_rl_cfg import dhav1w_highspeed_stride3_gait_mirror_ppo_runner_cfg
from .highspeed_stride3_gait_sprint_env_cfg import CAT_GROUP

_LEARNING_RATE = 1.0e-4
_MAX_ITERATIONS = 2_500


def dhav1w_highspeed_stride3_gait_sprint_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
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
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_gait_sprint"
    return cfg
