"""dhav1w ``phase3_sprint2`` RL config: the Phase3 runner with stage 8's exploration settings.

Used by the Sprint2, Course, Turn and Robust tasks. Builds on
:func:`.rl_cfg.dhav1w_phase3_ppo_runner_cfg`; the networks are unchanged, so Phase3 checkpoints
of the same stage load into it.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .rl_cfg import dhav1w_phase3_ppo_runner_cfg


def dhav1w_phase3_sprint2_ppo_runner_cfg(stage: int = 5) -> RslRlOnPolicyRunnerCfg:
    """Sprint round 2: the Phase3 runner of ``stage`` with stage 8's exploration settings
    (entropy 0.003 -> 0.001, std cap 0.5 -> 0.4). The Sprint run (p3_s5f) ended with the mean std
    0.40 -> 0.45 and all four hips and all four wheels pinned at the 0.5 cap; thigh/calf ~0.40."""
    cfg = dhav1w_phase3_ppo_runner_cfg(stage=stage)
    cfg.algorithm.entropy_coef = 0.001
    cfg.actor.distribution_cfg = {**cfg.actor.distribution_cfg, "std_range": (1e-6, 0.4)}
    return cfg
