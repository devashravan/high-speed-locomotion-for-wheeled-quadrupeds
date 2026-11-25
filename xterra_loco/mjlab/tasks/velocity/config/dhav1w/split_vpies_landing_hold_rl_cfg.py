"""dhav1w split-head VPIES ladder, Exp A8c "landing, cap holds at the
reachable speed": the A8b runner config under its own experiment name.
Network, wheel target soft limit and PPO are A7's, so A8b checkpoints
warm-start it; the stage's change is in the curriculum
(:mod:`.phase2_env_cfg_split_vpies_landing_hold`)."""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .split_vpies_landing_settle_rl_cfg import dhav1w_split_vpies_landing_settle_ppo_runner_cfg


def dhav1w_split_vpies_landing_hold_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_split_vpies_landing_settle_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_landing_hold"
    return cfg
