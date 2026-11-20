"""RL config for the DHAV-1W split-head VPIES "stroke" stage
(``phase2_env_cfg_split_vpies_stroke.py``).

Builds on :func:`.split_vpies_unlocked_rl_cfg.dhav1w_split_vpies_unlocked_ppo_runner_cfg`
(stage 2: same network, split 32 rad/s, wheel soft limit 38 / 40 rad/s, std
cap 0.5, ``leg_lr_scale`` 0.3, mirror bias 0) and changes one thing: the
algorithm becomes :class:`xterra_loco.mjlab.rl.split_vpies_cat_ppo.SplitVpiesCatPPO`,
split-VPIES PPO + Constraints as Terminations (Chane-Sane et al., IROS 2024),
reading its termination probability from the env's ``cat`` observation group.

The network is unchanged (actor and critic shapes, the actor's inputs and the
JIT export), so a Phase 2 checkpoint warm-starts under the strict load.
``clip_actions`` and every deploy-contract field are inherited untouched.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import SplitVpiesCatPpoCfg, SplitVpiesPpoCfg

from .split_vpies_unlocked_rl_cfg import dhav1w_split_vpies_unlocked_ppo_runner_cfg

_CAT_GROUP = "cat"


def dhav1w_split_vpies_stroke_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Stage 2 split-head VPIES runner cfg with CaT (see the module docstring)."""
    cfg = dhav1w_split_vpies_unlocked_ppo_runner_cfg()
    assert isinstance(cfg.algorithm, SplitVpiesPpoCfg)
    cfg.algorithm = SplitVpiesCatPpoCfg(
        **{k: v for k, v in vars(cfg.algorithm).items() if k != "class_name"},
        cat_group=_CAT_GROUP,
    )
    cfg.experiment_name = "mjlab/dhav1w_split_vpies_stroke"
    return cfg
