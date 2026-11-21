"""MoE runner cfg for SprintTrotRefScratchRowCapsSettleH30Phase: RefScratchExploreCapped's
with the action noise brought down toward the sprint stages'.

On top of :func:`.moe_ref_scratch_explore_capped_h30_phase_rl_cfg.dhav1w_moe_ref_scratch_explore_capped_h30_phase_ppo_runner_cfg`.
Why (RefScratchExploreCapped run 2026-11-21_22-52-38, iterations 2804 ->
6400): every leg std sat at the 0.5 cap and every wheel std at the 1.0 cap the
whole run, and the entropy stayed at 14.38 (16 x (1.42 + ln std)): the policy
never lowered its noise. The MoE line that reached a 6.1 m/s cap (FlyTrot ->
RsiImit -> RowCaps) trained at wheel 0.25 / leg 0.40 caps with entropy 0.002,
entropy ~5.7; the earlier sprint stages at 0.25 / 0.30 with 0.001. The
scratch run's actions are 4x (wheels) and 1.25x (legs) that noisy, which the
training rewards and the terrain exams are judged under.

* ``wheel_std_max`` 1.0 -> ``WHEEL_STD_MAX`` = 0.5 (2.5 rad/s of wheel-speed
  noise), half way to the MoE line's 0.25: the first scratch run, at 0.25 from
  the start, never began moving.
* ``leg_std_max`` 0.5 -> ``LEG_STD_MAX`` = 0.40, the MoE line's.
* ``entropy_coef`` 0.005 -> ``ENTROPY_COEF`` = 0.002, the MoE line's.

Algorithm settings only: ``--resume`` from a RefScratchExploreCapped checkpoint
keeps weights, optimizer and curricula; the std is projected into the new caps
after the first update.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_ref_scratch_explore_capped_h30_phase_rl_cfg import (
    dhav1w_moe_ref_scratch_explore_capped_h30_phase_ppo_runner_cfg,
)

WHEEL_STD_MAX = 0.5
LEG_STD_MAX = 0.40
ENTROPY_COEF = 0.002


def dhav1w_moe_ref_scratch_settle_h30_phase_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_ref_scratch_explore_capped_h30_phase_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    assert cfg.algorithm.project_std, "the caps act through project_std"
    cfg.algorithm.wheel_std_max = WHEEL_STD_MAX
    cfg.algorithm.leg_std_max = LEG_STD_MAX
    cfg.algorithm.entropy_coef = ENTROPY_COEF
    return cfg
