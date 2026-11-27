"""dhav1w split-head VPIES ladder, Exp B3c "terrain, yaw": B3's runner config
(std cap 0.4) under its own experiment name, a 150-iteration run saved every
50. Stage changes: :mod:`.phase2_env_cfg_split_vpies_terrain_yaw`."""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .split_vpies_terrain_clean_rl_cfg import dhav1w_split_vpies_terrain_clean_ppo_runner_cfg


def dhav1w_split_vpies_terrain_yaw_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_split_vpies_terrain_clean_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_terrain_yaw"
    cfg.max_iterations = 150
    cfg.save_interval = 50
    return cfg
