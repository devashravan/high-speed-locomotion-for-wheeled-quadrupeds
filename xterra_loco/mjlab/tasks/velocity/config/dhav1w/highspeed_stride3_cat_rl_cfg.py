"""Runner cfg for the ``highspeed_stride3_cat`` task (see ``highspeed_stride3_cat_env_cfg.py``).

:func:`.highspeed_stride3_hist_rl_cfg.dhav1w_highspeed_stride3_hist_ppo_runner_cfg`
with the algorithm swapped for ``CaTSymmetricVelocityEstimatorPPO``
(``rl/cat_ppo.py``): the same staged symmetry, plus CaT soft terminations read
from the env's ``cat`` observation group. Same networks, so a
``highspeed_stride3_hist`` checkpoint warm-starts as is.
"""

import copy
import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import CaTSymmetricVelocityEstimatorPpoCfg

from .highspeed_stride3_cat_env_cfg import CAT_GROUP
from .highspeed_stride3_hist_rl_cfg import dhav1w_highspeed_stride3_hist_ppo_runner_cfg


def dhav1w_highspeed_stride3_cat_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride3_hist_ppo_runner_cfg())
    base = cfg.algorithm
    cfg.algorithm = CaTSymmetricVelocityEstimatorPpoCfg(
        **{f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.name != "class_name"},
        cat_group=CAT_GROUP,
    )
    cfg.max_iterations = 2_000
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_cat"
    return cfg
