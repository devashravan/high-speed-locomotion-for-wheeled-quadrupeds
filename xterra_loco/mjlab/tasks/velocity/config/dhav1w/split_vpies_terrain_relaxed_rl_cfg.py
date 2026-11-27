"""dhav1w split-head VPIES ladder, Exp B1b "terrain, relaxed": B1's runner
config with the action-std cap lowered 0.5 -> 0.4, under its own experiment
name. The cap is one bound shared by all 16 action dims (``std_range``); it
bounds exploration noise only, not the network, so B1 checkpoints warm-start
it. B1's wheel std reached the 0.5 cap at ~iteration 415 (0.41 at ~300) and
kept pushing on it, as in every stage since A5; at 0.4 the wheels stay near
B1 model_300's level, the hips (B1 ~0.49) are trimmed to 0.4 and the thighs
and calves (~0.36-0.39) are untouched. Stage changes:
:mod:`.phase2_env_cfg_split_vpies_terrain_relaxed`."""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .split_vpies_terrain_rl_cfg import dhav1w_split_vpies_terrain_ppo_runner_cfg

_STD_CAP = 0.4


def dhav1w_split_vpies_terrain_relaxed_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_split_vpies_terrain_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_terrain_relaxed"
    dist = dict(cfg.actor.distribution_cfg)
    dist["std_range"] = (dist["std_range"][0], _STD_CAP)
    dist["init_std"] = min(float(dist["init_std"]), _STD_CAP)
    cfg.actor.distribution_cfg = dist
    return cfg
