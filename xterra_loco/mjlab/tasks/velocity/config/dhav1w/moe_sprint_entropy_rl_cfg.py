"""MoE runner cfg with the entropy bonus back up: ``entropy_coef`` 0.001 -> 0.002.

On top of :func:`.moe_sprint_wheel_std_rl_cfg.dhav1w_moe_sprint_wheel_std_ppo_runner_cfg`
(``project_std``, wheel std capped at 0.25). In the SprintTrotWide run
``Loss/entropy`` fell 0.43 -> -1.16 without levelling off: the four wheel dims
sat at their 0.25 cap the whole run, so the fall is the leg dims
(``Policy/mean_std`` 0.250 -> 0.227), the ones that have to explore the trot.
The wheel cap stays (the speed exam runs on stochastic rollouts). Network,
observations and actions are unchanged, so a SprintTrotWide checkpoint resumes
onto it.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_sprint_wheel_std_rl_cfg import dhav1w_moe_sprint_wheel_std_ppo_runner_cfg

ENTROPY_COEF = 0.002


def dhav1w_moe_sprint_entropy_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_sprint_wheel_std_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.algorithm.entropy_coef = ENTROPY_COEF
    return cfg
