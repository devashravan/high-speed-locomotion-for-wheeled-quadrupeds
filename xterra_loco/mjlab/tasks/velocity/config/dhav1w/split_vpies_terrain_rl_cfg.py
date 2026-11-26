"""dhav1w split-head VPIES ladder, Exp B1 "terrain": the A10 runner config
under its own experiment name. Network and PPO are A10's, so A10 checkpoints
warm-start it; the stage's changes are in the terrain, the curriculum and the
rewards (:mod:`.phase2_env_cfg_split_vpies_terrain`)."""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .split_vpies_sprint_rl_cfg import dhav1w_split_vpies_sprint_ppo_runner_cfg


def dhav1w_split_vpies_terrain_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_split_vpies_sprint_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_terrain"
    return cfg
