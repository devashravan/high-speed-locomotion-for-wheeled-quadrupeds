"""Runner cfg for the ``highspeed_stride3_gait_sprint3`` task (see
``highspeed_stride3_gait_sprint3_env_cfg.py``).

The gait_sprint2 runner cfg (mirror-equivariant velocity-estimator actor, stock
``VelocityEstimatorPPO``, no CaT, action std cap 0.35, entropy 0.001, lr 1e-4)
with 2000 iterations. The std cap is unchanged, but the warm start now passes
through ``XTerraOnPolicyRunner._unfreeze_std``: the entries of gait_sprint2
``model_1400`` still above 0.35 (inherited from model_700's ~0.5 and frozen by the
clamp for the whole sprint2 run) move to 0.315 and train again.

Same networks: gait_sprint2 ``model_1400`` loads with ``--warm_start``.
Register with ``Dhav1wVelocityEstimatorRunner``.
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride3_gait_sprint2_rl_cfg import dhav1w_highspeed_stride3_gait_sprint2_ppo_runner_cfg

_MAX_ITERATIONS = 2_000


def dhav1w_highspeed_stride3_gait_sprint3_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_stride3_gait_sprint2_ppo_runner_cfg())
    assert cfg.actor.mirror, "built for the mirror-equivariant actor"
    cfg.max_iterations = _MAX_ITERATIONS
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_gait_sprint3"
    return cfg
