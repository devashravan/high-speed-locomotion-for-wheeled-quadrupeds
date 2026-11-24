"""RL config for the split-head VPIES fine-tune stage (Phase 3): warm starts
from a trained Phase 2 policy.

Builds on :func:`.split_vpies_rl_cfg.dhav1w_split_vpies_unlocked_ppo_runner_cfg`
(same network, so the strict warm start loads) with two changes:

- ``learning_rate`` 1e-4 (Phase 2: 1e-3). A warm start restarts the adaptive
  rate from the config's value; 1e-3 on a converged policy blew the KL up
  (Arpit, ~140). The donor ended Phase 2 at ~1.1e-4.
- ``unlock_wheel_std`` 0.5: the runner sets the wheel action std to this
  after every warm start (written for the Phase 1 -> 2 unlock, 0.2). The
  Phase 2 donor's wheel std is 0.5 (the cap), so the fine-tune keeps it
  instead of cutting the wheel exploration on the first iteration.

No architecture change.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import SplitVpiesActorCfg

from .split_vpies_rl_cfg import _UNLOCKED_STD_CAP, dhav1w_split_vpies_unlocked_ppo_runner_cfg

_FT_LEARNING_RATE = 1.0e-4
_FT_MAX_ITERATIONS = 800


def dhav1w_split_vpies_ft_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Phase 3 runner cfg: Phase 2's PPO at lr 1e-4, the donor's wheel std kept."""
    cfg = dhav1w_split_vpies_unlocked_ppo_runner_cfg(learning_rate=_FT_LEARNING_RATE)
    assert isinstance(cfg.actor, SplitVpiesActorCfg)
    cfg.actor.unlock_wheel_std = _UNLOCKED_STD_CAP
    cfg.max_iterations = _FT_MAX_ITERATIONS
    cfg.experiment_name = "mjlab/dhav1w_deva_ft"
    return cfg
