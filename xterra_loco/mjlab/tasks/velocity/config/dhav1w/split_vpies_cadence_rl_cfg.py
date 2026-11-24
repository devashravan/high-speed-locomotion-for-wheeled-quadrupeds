"""RL config for the DHAV-1W split-head VPIES "cadence" stage (Exp A5,
``phase2_env_cfg_split_vpies_cadence.py``).

As :func:`.split_vpies_launch_rl_cfg.dhav1w_split_vpies_launch_ppo_runner_cfg`
(Phase 2's network and PPO, entropy 0.002, std cap 0.5) with CaT
(:class:`~xterra_loco.mjlab.rl.config.SplitVpiesCatPpoCfg`), which reads the
env's ``cat`` observation group: here only the same-side wheel-gap
constraint, the guard for the wider stroke window.

Same network: an A4 checkpoint warm-starts under the strict load.
``clip_actions`` and every deploy-contract field are inherited untouched.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import SplitVpiesCatPpoCfg, SplitVpiesPpoCfg

from .split_vpies_launch_rl_cfg import dhav1w_split_vpies_launch_ppo_runner_cfg

_CAT_GROUP = "cat"


def dhav1w_split_vpies_cadence_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """A4's runner cfg with CaT, for the cadence stage."""
    cfg = dhav1w_split_vpies_launch_ppo_runner_cfg()
    assert isinstance(cfg.algorithm, SplitVpiesPpoCfg)
    cfg.algorithm = SplitVpiesCatPpoCfg(
        **{k: v for k, v in vars(cfg.algorithm).items() if k != "class_name"},
        cat_group=_CAT_GROUP,
    )
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_cadence"
    return cfg
