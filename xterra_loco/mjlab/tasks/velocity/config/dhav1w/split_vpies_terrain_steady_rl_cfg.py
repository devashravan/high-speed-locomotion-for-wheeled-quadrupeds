"""dhav1w split-head VPIES ladder, Exp B3g "terrain, steady": B3c's runner
config (std cap 0.4, 150 iterations saved every 50) under its own experiment
name. Stage changes: :mod:`.phase2_env_cfg_split_vpies_terrain_steady`."""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .split_vpies_terrain_yaw_rl_cfg import dhav1w_split_vpies_terrain_yaw_ppo_runner_cfg


def dhav1w_split_vpies_terrain_steady_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_split_vpies_terrain_yaw_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_terrain_steady"
    return cfg
