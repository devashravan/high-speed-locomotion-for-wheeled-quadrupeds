"""RL config for E6 / E6c: the CPG ablation runner cfg with a tighter std.

Builds on :func:`.cpg_rl_cfg.dhav1w_cpg_ppo_runner_cfg`. Same networks, PPO
constants and ``clip_actions``; only the action-noise ceiling and the entropy
bonus change.

Why (E5 s42 run): ``Policy/mean_std`` climbed 0.6 -> 1.2 and the wheel std
(dim_03) to ~2.0 (+-10 rad/s of noise on a 45 rad/s wheel) while entropy rose
14 -> 25; at ~2450 iterations the fleet collapsed (fall fraction ~1). A
learning policy should not need std > 1.5 on any dim.
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .cpg_rl_cfg import dhav1w_cpg_ppo_runner_cfg

STD_MAX = 1.5
ENTROPY_COEF = 0.005


def dhav1w_cpg_stable_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_cpg_ppo_runner_cfg())
    dist = dict(cfg.actor.distribution_cfg)
    dist["std_range"] = (dist["std_range"][0], STD_MAX)
    cfg.actor.distribution_cfg = dist
    cfg.algorithm.entropy_coef = ENTROPY_COEF
    return cfg
