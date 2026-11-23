"""RL config for the DHAV-1W split-head VPIES "launch" stage (Exp A4,
``phase2_env_cfg_split_vpies_launch.py``).

Phase 2's: :func:`.split_vpies_unlocked_rl_cfg.dhav1w_split_vpies_unlocked_ppo_runner_cfg`
(stage 2 network, split 32 rad/s, wheel soft limit 38 / 40, ``leg_lr_scale``
0.3, split-VPIES PPO, entropy 0.002, std cap 0.5), own experiment name. No
CaT: the stage has no CaT constraint.

Same network: Phase 2 ``model_1500.pt`` warm-starts under the strict load.
``clip_actions`` and every deploy-contract field are inherited untouched.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .split_vpies_unlocked_rl_cfg import dhav1w_split_vpies_unlocked_ppo_runner_cfg


def dhav1w_split_vpies_launch_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Stage 2 split-head VPIES runner cfg for the launch stage."""
    cfg = dhav1w_split_vpies_unlocked_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_launch"
    return cfg
