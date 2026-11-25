"""dhav1w split-head VPIES ladder, Exp A8b "landing, steady-state cap": the
A8 (landing) runner config under its own experiment name. Network, wheel
target soft limit and PPO are A7's, so A7 checkpoints warm-start it; the
stage's changes are in the curriculum
(:mod:`.phase2_env_cfg_split_vpies_landing_settle`)."""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .split_vpies_landing_rl_cfg import dhav1w_split_vpies_landing_ppo_runner_cfg


def dhav1w_split_vpies_landing_settle_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_split_vpies_landing_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_landing_settle"
    return cfg
