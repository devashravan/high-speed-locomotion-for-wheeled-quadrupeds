"""dhav1w split-head VPIES ladder, Exp B3 "terrain, clean": B2's runner
config (std cap 0.4) under its own experiment name. Stage changes:
:mod:`.phase2_env_cfg_split_vpies_terrain_clean`."""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .split_vpies_terrain_smooth_rl_cfg import dhav1w_split_vpies_terrain_smooth_ppo_runner_cfg


def dhav1w_split_vpies_terrain_clean_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_split_vpies_terrain_smooth_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_terrain_clean"
    return cfg
