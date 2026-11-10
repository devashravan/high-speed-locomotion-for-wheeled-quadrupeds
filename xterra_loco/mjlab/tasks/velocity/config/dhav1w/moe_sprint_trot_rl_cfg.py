"""MoE runner cfg for the sprint-trot env: std pulled back into its cap, less entropy.

On top of :func:`.moe_sprint_std_proj_rl_cfg.dhav1w_moe_sprint_std_proj_ppo_runner_cfg`
(``project_std``: the action std parameter is clamped into its 0.5 cap after
every update, so the frozen wheel dims at 1.02-1.04 come back to 0.5 and can
learn again): ``entropy_coef`` 0.003 -> 0.001. In the sprint-turn run
``Loss/entropy`` climbed 8.0 -> 9.6 with the leg stds rising to 0.47-0.49,
next to the cap; that noise drives the at-cap falls (~8 %) and the jerkier
gait (action_rate, smoothness, joint_torque_rate all worsening). Network,
observations and actions are unchanged, so a sprint-turn checkpoint resumes
onto it.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_sprint_std_proj_rl_cfg import dhav1w_moe_sprint_std_proj_ppo_runner_cfg

ENTROPY_COEF = 0.001


def dhav1w_moe_sprint_trot_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_sprint_std_proj_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.algorithm.entropy_coef = ENTROPY_COEF
    return cfg
