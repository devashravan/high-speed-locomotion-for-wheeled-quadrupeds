"""Runner cfg for the ``highspeed_stride3_gait_sprint6`` tasks (see
``highspeed_stride3_gait_sprint6_env_cfg.py``).

The gait_sprint5 runner cfg (mirror-equivariant velocity-estimator actor, std
cap 0.35 with unfreeze on load, entropy 0.001, lr 1e-4, 2000 iterations) with
``CaTVelocityEstimatorPPO`` reading the env's ``cat`` group (gait_sprint's CaT,
CHANGES §10). ``num_steps_per_env`` must stay 24 (the env cfg's schedule
counts env steps as iterations x 24).

Same networks: sprint5 ``model_1900`` (variants A, B) or sprint4 ``model_300``
(variant C) load with ``--warm_start``. Train with ``--max_delay 6``. Register
with ``Dhav1wVelocityEstimatorRunner``.
"""

import copy
import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import CaTVelocityEstimatorPpoCfg, VelocityEstimatorPpoCfg

from .highspeed_stride3_gait_sprint5_env_cfg import _STEPS_PER_IT
from .highspeed_stride3_gait_sprint5_rl_cfg import dhav1w_highspeed_stride3_gait_sprint5_ppo_runner_cfg
from .highspeed_stride3_gait_sprint6_env_cfg import CAT_GROUP

_MAX_ITERATIONS = 2_000


def dhav1w_highspeed_stride3_gait_sprint6_ppo_runner_cfg(
    experiment: str = "highspeed_stride3_gait_sprint6",
) -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride3_gait_sprint5_ppo_runner_cfg())
    assert cfg.actor.mirror, "built for the mirror-equivariant actor"
    assert cfg.num_steps_per_env == _STEPS_PER_IT, cfg.num_steps_per_env
    base = cfg.algorithm
    assert type(base) is VelocityEstimatorPpoCfg, type(base)
    cfg.algorithm = CaTVelocityEstimatorPpoCfg(
        **{f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.name != "class_name"},
        cat_group=CAT_GROUP,
    )
    cfg.max_iterations = _MAX_ITERATIONS
    cfg.experiment_name = f"mjlab/dhav1w_{experiment}"
    return cfg


def dhav1w_highspeed_stride3_gait_sprint6_nostance_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Variant B: own experiment folder."""
    return dhav1w_highspeed_stride3_gait_sprint6_ppo_runner_cfg("highspeed_stride3_gait_sprint6_nostance")
