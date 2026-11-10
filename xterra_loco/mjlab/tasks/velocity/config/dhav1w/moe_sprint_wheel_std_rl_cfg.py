"""MoE runner cfg with the wheel action std capped at 0.25 (legs stay at 0.5).

On top of :func:`.moe_sprint_trot_rl_cfg.dhav1w_moe_sprint_trot_ppo_runner_cfg`
(``project_std``, ``entropy_coef`` 0.001): ``wheel_std_max`` 0.25. In the
sprint-trot run the leg stds fell 0.47 -> 0.22-0.30 while the four wheel dims
sat at the 0.5 cap for all 3000 iterations: 0.5 x 5 = 2.5 rad/s of wheel-speed
noise, about 0.2 m/s per wheel. The speed curriculum's exam runs on these
stochastic rollouts, and the at-cap error stayed at 0.51-0.53 m/s against a
0.46 m/s bar (the cap stalled at 4.6), while the deterministic policy tracks a
4.4 m/s command within 0.05 m/s in sim2sim. Network, observations and actions
are unchanged, so a sprint-trot checkpoint resumes onto it; its first update
brings the wheel dims to 0.25.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_sprint_trot_rl_cfg import dhav1w_moe_sprint_trot_ppo_runner_cfg

WHEEL_STD_MAX = 0.25


def dhav1w_moe_sprint_wheel_std_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_sprint_trot_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.algorithm.wheel_std_max = WHEEL_STD_MAX
    return cfg
