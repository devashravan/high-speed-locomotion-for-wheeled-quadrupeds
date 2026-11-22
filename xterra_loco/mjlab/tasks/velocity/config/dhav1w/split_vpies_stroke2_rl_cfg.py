"""RL config for the DHAV-1W split-head VPIES "stroke 2" stage
(``phase2_env_cfg_split_vpies_stroke2.py``).

As :func:`.split_vpies_stroke_rl_cfg.dhav1w_split_vpies_stroke_ppo_runner_cfg`
(stage 2 network, split 32 rad/s, wheel soft limit 38 / 40, ``leg_lr_scale``
0.3, mirror bias 0, split-VPIES PPO + CaT) with less exploration noise:

  - entropy 0.002 -> 0.0005 and std cap 0.5 -> 0.35. Run
    2026-11-21_13-51-47_stroke (+ its resume): the four wheel stds sat at the
    0.5 cap from iteration ~600 and the hip stds reached it too (entropy
    4.2 -> 7.8), about +-2.5 rad/s of random wheel target, while the flat
    tracking error held at 12-15 % and kept the speed cap at 4.7 m/s. A warm
    start projects the donor's stds onto the new cap, and the runner resets the
    wheel std to ``unlock_wheel_std`` (0.2).

Same network: a stroke checkpoint warm-starts under the strict load.
``clip_actions`` and every deploy-contract field are inherited untouched.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import SplitVpiesCatPpoCfg, SplitVpiesPpoCfg

from .split_vpies_unlocked_rl_cfg import dhav1w_split_vpies_unlocked_ppo_runner_cfg

_ENTROPY_COEF = 0.0005  # stroke stage: 0.002
_STD_CAP = 0.35  # stroke stage: 0.5
_CAT_GROUP = "cat"


def dhav1w_split_vpies_stroke2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Stage 2 split-head VPIES runner cfg, CaT, lower exploration noise."""
    cfg = dhav1w_split_vpies_unlocked_ppo_runner_cfg(entropy_coef=_ENTROPY_COEF, std_cap=_STD_CAP)
    assert isinstance(cfg.algorithm, SplitVpiesPpoCfg)
    cfg.algorithm = SplitVpiesCatPpoCfg(
        **{k: v for k, v in vars(cfg.algorithm).items() if k != "class_name"},
        cat_group=_CAT_GROUP,
    )
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_stroke2"
    return cfg
