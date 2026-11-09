"""MoE runner cfg for the sprint env: less exploration noise.

In the M3bEstV2ContS6 run ``Loss/entropy`` rose 9.5 -> 12.3 and only levelled
off late, with the action std capped only at 4.0 (a wheel std of 1.0 is
already +-5 rad/s of target noise). soumil_old's Phase3 Stage 2 measured the
same thing: at-cap falls of 11-14 % that the deterministic policy did not
have, i.e. exploration noise, and lowered ``std_range`` 4.0 -> 0.6 -> 0.5
and ``entropy_coef`` 0.005 -> 0.003. A new gait (leg propulsion) has to be
found against that noise, so the sprint stage takes both.

On top of :func:`.moe_stable_lr_rl_cfg.dhav1w_moe_stable_lr_ppo_runner_cfg`:
``actor.distribution_cfg["std_range"]`` (1e-6, 0.5), ``entropy_coef`` 0.003.
The std is clamped in the forward pass, so a checkpoint whose std parameter
is above 0.5 loads and acts with 0.5. Network, observations and actions are
unchanged, and the experiment name is the same, so a M3bEstV2ContS6
checkpoint resumes onto it.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .moe_stable_lr_rl_cfg import dhav1w_moe_stable_lr_ppo_runner_cfg

STD_CAP = 0.5
ENTROPY_COEF = 0.003


def dhav1w_moe_sprint_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_stable_lr_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    cfg.actor.distribution_cfg = {**cfg.actor.distribution_cfg, "std_range": (1e-6, STD_CAP)}
    cfg.algorithm.entropy_coef = ENTROPY_COEF
    return cfg
