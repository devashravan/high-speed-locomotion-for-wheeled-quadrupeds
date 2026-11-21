"""MoE runner cfg for SprintTrotRefScratchExploreH30Phase: RefScratch's with
Phase1's exploration.

On top of :func:`.moe_ref_scratch_h30_phase_rl_cfg.dhav1w_moe_ref_scratch_h30_phase_ppo_runner_cfg`.
The exploration limits come from the late sprint stages, where they cut action
noise on a policy that already ran; from scratch they kept it from finding out
that moving pays. In the RefScratch run every wheel's std sat on its 0.25 cap
for all 470 iterations (0.25 x the wheel scale 5 = 1.25 rad/s, ~0.1 m/s of
speed noise) while the leg std shrank 0.40 -> 0.29. Phase1, the only scratch
run here that learned, used:

* ``entropy_coef`` 0.01 (was 0.002);
* ``std_range`` (1e-6, 4.0) (was (1e-6, 0.5)), with the per-group caps off
  (``wheel_std_max``, ``leg_std_max`` = None; were 0.25 / 0.40). ``init_std``
  1.0 then really starts at 1.0.

The caps are an algorithm setting, not part of the network, so a later stage
can put them back with ``--resume``.
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_ref_scratch_h30_phase_rl_cfg import dhav1w_moe_ref_scratch_h30_phase_ppo_runner_cfg

ENTROPY_COEF = 0.01
STD_RANGE = (1.0e-6, 4.0)


def dhav1w_moe_ref_scratch_explore_h30_phase_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_ref_scratch_h30_phase_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.algorithm.entropy_coef = ENTROPY_COEF
    cfg.algorithm.wheel_std_max = None
    cfg.algorithm.leg_std_max = None
    dist = copy.deepcopy(cfg.actor.distribution_cfg)
    dist["std_range"] = STD_RANGE
    cfg.actor.distribution_cfg = dist
    return cfg
