"""RL config for the DHAV-1W split-head VPIES "legwork" stage (Exp A6,
``phase2_env_cfg_split_vpies_legwork.py``).

A4's :func:`.split_vpies_launch_rl_cfg.dhav1w_split_vpies_launch_ppo_runner_cfg`
(Phase 2's network and PPO, entropy 0.002, std cap 0.5, no CaT), own
experiment name. Same network: A4 ``model_300.pt`` warm-starts under the
strict load. ``clip_actions`` and every deploy-contract field are inherited
untouched.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .split_vpies_launch_rl_cfg import dhav1w_split_vpies_launch_ppo_runner_cfg


def dhav1w_split_vpies_legwork_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """A4's runner cfg under the legwork experiment name."""
    cfg = dhav1w_split_vpies_launch_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_legwork"
    return cfg
