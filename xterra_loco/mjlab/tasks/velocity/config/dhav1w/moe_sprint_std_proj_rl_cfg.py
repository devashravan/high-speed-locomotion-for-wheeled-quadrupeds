"""MoE sprint runner cfg with the action std projected into its range.

Why: :mod:`.moe_sprint_rl_cfg` capped the action std at 0.5, but rsl-rl
applies the cap as ``std_param.clamp(...)`` in the forward pass, and a clamp
passes no gradient for a parameter outside its range. The four wheel dims
were at 1.02-1.04 when the cap came in (model_4999), so they are frozen:
identical to three decimals in model_6400 and model_7500, while the leg dims
kept learning. Every training rollout drives the wheels with 0.5 x 5 =
2.5 rad/s of target noise that PPO cannot lower, and the speed exam, which
judges those noisy rollouts, sees ~0.45 m/s at the cap while the
deterministic policy tracks within 0.06-0.08 m/s in a straight line.

``algorithm.project_std``: after every optimizer step the std parameter is
clamped into ``std_range``, so it sits at most at the cap, where the gradient
flows. Network, observations and actions are unchanged, so a sprint-stage
checkpoint resumes onto it; its first update brings the wheel dims to 0.5.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_sprint_rl_cfg import dhav1w_moe_sprint_ppo_runner_cfg


def dhav1w_moe_sprint_std_proj_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_sprint_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.algorithm.project_std = True
    return cfg
