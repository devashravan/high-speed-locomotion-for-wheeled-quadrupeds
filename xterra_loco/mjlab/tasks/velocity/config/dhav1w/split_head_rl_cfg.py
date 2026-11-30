"""RL configs for the DHAV-1W split-head actor (``rl/split_head.py``),
soft-lock ladder: stage 1 and stage 2 in one file.

Each function builds on its split VPIES counterpart in
:mod:`.split_vpies_rl_cfg` (its PPO constants, leg std floor, std caps, wheel
feed-forward, split cap and wheel limit, critic) and swaps the actor for
``SplitHeadActorCfg`` and the algorithm for ``SplitHeadPpoCfg``:

- Network: leg estimator MLP (128, 64) on the newest 20 frames, leg head
  (256, 128, 64) on the newest 5, wheel head (64, 32) on the newest 3; the
  env's actor history stays 20 frames.
- The actor fields taken from the parent are listed in ``_FROM_PARENT``: the
  feed-forward, the stage flags and the action distribution. The parent's
  heads and encoders are not carried over.
- ``contact_loss_coef`` 1.0 (estimator contact BCE vs the summed MSE).

Stages:
  - Stage 1 (:func:`dhav1w_split_head_softlock_ppo_runner_cfg`, Phase 1 from
    scratch): wheels locked, init std 0.6, std cap 1.0, leg std floor 0.6 to
    iteration 600 and 0 at 1200.
  - Stage 1 warm (:func:`dhav1w_split_head_softlock_warm_ppo_runner_cfg`,
    Phase 2): the same with no leg std floor.
  - Stage 2 (:func:`dhav1w_split_head_unlocked_ppo_runner_cfg`, Phase 3):
    wheels unlocked, split cap 32 rad/s, wheel targets soft-limited at knee
    40 / max 45 rad/s, std cap 0.35 and entropy 0 (the split VPIES stage 2:
    0.5 and 0.002), ``leg_lr_scale`` 0.3 on the leg head; the runner sets
    the wheel std to 0.2 on the warm start. In Phase 3 run
    2026-11-29_18-50-13 (cap 0.5, entropy 0.002) the std of every action
    dim rose from the start, the wheels and front hips to the cap by
    iterations 900-1100, with ``wheel_contact_slip`` and ``self_collision``
    terminations.
  - Stage 2 warm (:func:`dhav1w_split_head_unlocked_warm_ppo_runner_cfg`,
    Phase 4 on): the same, warm-started from a stage 2 donor, so the runner
    keeps the donor's wheel std (``unlock_wheel_std`` None). Phase 4 run
    2026-11-30_15-51-57 used the stage 2 cfg: model_2700's wheel std
    (0.088-0.121) was reset to 0.2 at iteration 0.
All four build the same network (identical parameter shapes), so each phase
warm-starts the next under the strict load.

The env must provide the estimator's label groups ``leg_est_target`` and
``wheel_contact_target`` (the runner checks them at startup).

Architecture change: train from scratch, and commit the config together with
the checkpoint it produced (README section 1).
"""

import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import SplitHeadActorCfg, SplitHeadPpoCfg
from xterra_loco.mjlab.rl.runner import XTerraSplitHeadRunner

from .rl_cfg import _assert_dhav1w_deploy_contract
from .split_vpies_rl_cfg import (
    dhav1w_split_vpies_softlock_ppo_runner_cfg,
    dhav1w_split_vpies_softlock_warm_ppo_runner_cfg,
    dhav1w_split_vpies_unlocked_ppo_runner_cfg,
)

_HISTORY = 20  # env actor history (frames); the deploy contract's history length
_EST_HISTORY = 20
_LEG_HISTORY = 5
_WHEEL_HISTORY = 3
_LEG_HIDDEN_DIMS = (256, 128, 64)
_WHEEL_HIDDEN_DIMS = (64, 32)
_EST_HIDDEN_DIMS = (128, 64)
_CONTACT_LOSS_COEF = 1.0

# ---- stage 2 ----
_UNLOCKED_ENTROPY = 0.0  # split VPIES stage 2: 0.002
_UNLOCKED_STD_CAP = 0.35  # upper end of std_range; split VPIES stage 2: 0.5

# Actor fields taken from the split VPIES parent cfg.
_FROM_PARENT = (
    "activation",
    "obs_normalization",
    "distribution_cfg",
    "mirror",
    "wheels_locked",
    "split_cap",
    "wheel_target_max",
    "wheel_target_knee",
    "unlock_wheel_std",
    "wheel_ff_gain",
    "wheel_half_track",
    "wheel_radius",
    "wheel_action_scale",
    "wheel_ff_max_speed",
    "wheel_ff_window",
    "wheel_ff_total_max_speed",
    "wheel_ff_kd",
    "wheel_ff_roll_torque",
    "wheel_ff_roll_damping",
    "wheel_ff_fade_speed",
    "wheel_ff_turn_torque",
    "wheel_ff_turn_wz_ref",
)


class Dhav1wSplitHeadRunner(XTerraSplitHeadRunner):
    """Split-head runner that asserts the dhav1w deploy contract at startup."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        _assert_dhav1w_deploy_contract(env)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


def _to_split_head(cfg: RslRlOnPolicyRunnerCfg) -> RslRlOnPolicyRunnerCfg:
    """Swap a split VPIES runner cfg's actor and algorithm for the split head's."""
    parent = cfg.actor
    cfg.actor = SplitHeadActorCfg(
        **{k: getattr(parent, k) for k in _FROM_PARENT},
        hidden_dims=_LEG_HIDDEN_DIMS,
        wheel_hidden_dims=_WHEEL_HIDDEN_DIMS,
        est_hidden_dims=_EST_HIDDEN_DIMS,
        history=_HISTORY,
        est_history=_EST_HISTORY,
        leg_history=_LEG_HISTORY,
        wheel_history=_WHEEL_HISTORY,
    )
    algo = {f.name: getattr(cfg.algorithm, f.name) for f in dataclasses.fields(cfg.algorithm) if f.name != "class_name"}
    cfg.algorithm = SplitHeadPpoCfg(**algo, contact_loss_coef=_CONTACT_LOSS_COEF)
    cfg.experiment_name = "mjlab/dhav1w_split_head"
    return cfg


def dhav1w_split_head_softlock_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Stage 1 runner cfg, from scratch (Phase 1)."""
    return _to_split_head(dhav1w_split_vpies_softlock_ppo_runner_cfg(wheels_locked=True))


def dhav1w_split_head_softlock_warm_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Stage 1 runner cfg warm-started from an earlier soft-lock phase (Phase 2): no leg std floor."""
    return _to_split_head(dhav1w_split_vpies_softlock_warm_ppo_runner_cfg())


def dhav1w_split_head_unlocked_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Stage 2 runner cfg: wheels unlocked (Phase 3)."""
    return _to_split_head(
        dhav1w_split_vpies_unlocked_ppo_runner_cfg(entropy_coef=_UNLOCKED_ENTROPY, std_cap=_UNLOCKED_STD_CAP)
    )


def dhav1w_split_head_unlocked_warm_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Stage 2 runner cfg warm-started from a stage 2 donor (Phase 4 on): keeps the donor's wheel std."""
    cfg = dhav1w_split_head_unlocked_ppo_runner_cfg()
    cfg.actor.unlock_wheel_std = None
    return cfg
