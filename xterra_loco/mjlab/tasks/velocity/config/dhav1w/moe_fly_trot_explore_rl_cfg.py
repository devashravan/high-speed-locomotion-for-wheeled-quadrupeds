"""MoE H12 runner cfg with more leg exploration for the flying trot.

On top of :func:`.moe_stride_h12_rl_cfg.dhav1w_moe_stride_h12_ppo_runner_cfg`
(LegClear's, leg std capped at 0.30, ``entropy_coef`` 0.001). In ToGait the
leg stds stayed at 0.23-0.28 for 1000 iterations (``Policy/mean_std`` 0.25
flat) and the gait did not move; going from a 0.27 s rolling trot to a
0.52 s flying trot needs larger coordinated changes than that noise tries.

``leg_std_max`` 0.30 -> 0.40 and ``entropy_coef`` 0.001 -> 0.002: in the
SprintTrotBarrier run 0.002 raised the leg stds 0.22 -> 0.30-0.39, and push
recovery in sim2sim fell to 50 when they reached 0.39 (``moe_sprint_leg_std``),
so the cap stays below that. The wheel cap (0.25) is unchanged. Network,
observations and actions are unchanged, so model_35900 resumes onto it.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_stride_h12_rl_cfg import dhav1w_moe_stride_h12_ppo_runner_cfg

LEG_STD_MAX = 0.40  # was 0.30
ENTROPY_COEF = 0.002  # was 0.001


def dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_stride_h12_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.algorithm.leg_std_max = LEG_STD_MAX
    cfg.algorithm.entropy_coef = ENTROPY_COEF
    return cfg
