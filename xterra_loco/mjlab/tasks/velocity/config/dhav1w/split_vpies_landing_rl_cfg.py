"""dhav1w split-head VPIES ladder, Exp A8 "landing": the A7 (wheel room)
runner config under its own experiment name. The network, its wheel target
soft limit (40 / 42 rad/s) and PPO are A7's, so A7 checkpoints warm-start it;
the stage's changes are rewards only
(:mod:`.phase2_env_cfg_split_vpies_landing`)."""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .split_vpies_wheelroom_rl_cfg import dhav1w_split_vpies_wheelroom_ppo_runner_cfg


def dhav1w_split_vpies_landing_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_split_vpies_wheelroom_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_landing"
    return cfg
