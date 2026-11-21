"""MoE runner cfg for SprintTrotRefScratchExploreCappedH30Phase: RefScratchExplore's
with the action noise capped again, for resuming that run once it moves.

On top of :func:`.moe_ref_scratch_explore_h30_phase_rl_cfg.dhav1w_moe_ref_scratch_explore_h30_phase_ppo_runner_cfg`.
Why (RefScratchExplore run 2026-11-21_12-39-08): uncapped, with entropy 0.01,
the std kept growing (wheels 2.3 -> 4.0, the std_range ceiling, legs 0.6 ->
1.0) as the speed cap passed 3.4 m/s. A wheel std above ~3 only saturates the
wheel target (|a| ~ 9 = 45 rad/s / scale 5). From iteration 2200 to 3400 falls
rose 0.44 -> 10 per window and the flat column's fall share 0.04 -> 0.97, while
the speed exam, which runs the mean action, kept its falls at 0.01-0.03 and
raised the cap to 4.4 m/s: the policy held, its noise tripped it. The run
learned to 3.3 m/s with wheel std 2.1-2.4 and leg std 0.6-0.7.

* ``wheel_std_max`` ``WHEEL_STD_MAX`` = 1.0 (5 rad/s, ~0.4 m/s of wheel-speed
  noise) and ``leg_std_max`` ``LEG_STD_MAX`` = 0.5: under the 2.5 / 0.8 where
  the falls began, above the sprint stages' 0.25 / 0.40, under which the first
  scratch run never started moving.
* ``entropy_coef`` 0.01 -> ``ENTROPY_COEF`` = 0.005.

Algorithm settings only: ``--resume`` from a RefScratchExplore checkpoint keeps
weights, optimizer, curricula and the step-based cost curriculum; the std is
clamped into the caps after the first update.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_ref_scratch_explore_h30_phase_rl_cfg import dhav1w_moe_ref_scratch_explore_h30_phase_ppo_runner_cfg

WHEEL_STD_MAX = 1.0
LEG_STD_MAX = 0.5
ENTROPY_COEF = 0.005


def dhav1w_moe_ref_scratch_explore_capped_h30_phase_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_ref_scratch_explore_h30_phase_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    assert cfg.algorithm.project_std, "the caps act through project_std"
    cfg.algorithm.wheel_std_max = WHEEL_STD_MAX
    cfg.algorithm.leg_std_max = LEG_STD_MAX
    cfg.algorithm.entropy_coef = ENTROPY_COEF
    return cfg
