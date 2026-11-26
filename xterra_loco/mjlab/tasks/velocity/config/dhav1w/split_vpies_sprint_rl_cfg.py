"""dhav1w split-head VPIES ladder, Exp A10 "sprint": the A8c runner config
under its own experiment name. Network, wheel target soft limit and PPO are
A7's, so A8b checkpoints warm-start it; the stage's changes are in the
rewards and the curriculum (:mod:`.phase2_env_cfg_split_vpies_sprint`)."""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .split_vpies_landing_hold_rl_cfg import dhav1w_split_vpies_landing_hold_ppo_runner_cfg


def dhav1w_split_vpies_sprint_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_split_vpies_landing_hold_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_sprint"
    return cfg
