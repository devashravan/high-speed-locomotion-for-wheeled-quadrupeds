"""RL configs for the DHAV-1W split-head VPIES actor (``rl/split_vpies.py``),
soft-lock ladder: stage 1 and stage 2 in one file.

Builds on :func:`.wheel_ff_vpies_rl_cfg.dhav1w_wheel_ff_vpies_ppo_runner_cfg`
(its encoder sizes, wheel feed-forward and PPO constants) and swaps the actor
for ``SplitVpiesActorCfg`` and the algorithm for ``SplitVpiesPpoCfg``. Both
stages build the same network (identical parameter shapes), so stage 2
warm-starts from stage 1 under the strict load.

Stage 1, :func:`dhav1w_split_vpies_softlock_ppo_runner_cfg` (from scratch,
``wheels_locked=True``): the legs learn to walk and run on held wheels; the
whole forward command goes to the leg head and the wheel targets are 0. The
env holds the wheels with a joint frictionloss that it lowers during training
(the soft lock). PPO: entropy 0.002, init std 0.6, std cap 1.0, lr 1e-3.
Leg std floor 0.6 up to iteration 600, down to 0 by 1200 (``leg_std_floor``,
see rl/split_vpies_ppo.py). Across the earlier runs the trot formed in the
order of early leg std: ~0.6 (run 2026-11-16_15-46-19, held there by the
since-fixed clamp bug) reached trot_gait >= 0.5 by ~200 iterations, 0.32-0.45
by ~1000-1100. Holding 0.6 to 600 gives 2-3x margin on that run, and the
release ends before the wheel lock loosens much (ramp 800 -> 2800). The cap
is a safety net, not a pin (floor = cap froze the std): 1.0 is about
+-0.25 rad on thigh / calf; if the leg stds sit at 1.0, it binds. That run
also had entropy 0.005, a fixed lock, other terrains and rewards, so the
anchor is not isolated.

Stage 2, :func:`dhav1w_split_vpies_unlocked_ppo_runner_cfg` (warm start,
``wheels_locked=False``): the forward command splits on every history frame,
the wheels take min(vx, ``split_cap`` x R) through the skid-steer feed-forward
plus the wheel head, the legs the rest. The wheel head's last layer starts at
zero, so the wheel targets start as the feed-forward alone; the runner sets
the wheel action std to ``unlock_wheel_std`` (0.2 = 1 rad/s). Against stage 1:
  - ``split_cap`` 32 rad/s (2.75 m/s). Cap 34 without a limit (run
    2026-11-17_22-12-58) commanded 40-43 rad/s and saturated the wheel
    torque; cap 30 (2026-11-18_22-16-01) left the stance axles 0.3-0.55 m/s
    faster than the rims at 4.5-5 m/s, so every stance braked.
  - Wheel targets soft-limited, knee 40 / max 45 rad/s (was 38 / 40): on a
    rolling wheel a leg pushes only through wheel torque,
    0.5 x (target - omega). 40 is the free-spin speed, not a limit; 45 is the
    curve's zero-torque speed and the env's clip. The soft limit stays: the
    clip is outside the policy, so a mean above 45 would drift with no
    gradient.
  - ``leg_lr_scale`` 0.3: the leg path trains at 0.3 x the adaptive PPO rate
    while the wheel head and the critic catch up.
  - std cap 0.6 -> 0.5 (init 0.5); the warm start projects the donor's leg
    std onto the cap. No leg std floor.

Mirror: the mean is exactly left/right equivariant, with no symmetry breaker
(no ``mirror_bias``, no ``diagonal_obs_offset``; both removed). Action noise
breaks a symmetric stand in training, encoder bias on the robot.

The env must provide the leg estimator's label group ``leg_vel_target``
(vx - mean wheel speed x R, vy, vz) next to ``vel_target``.

Architecture change: train from scratch, and commit the config together with
the checkpoint it produced (README section 1).
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import SplitVpiesActorCfg, SplitVpiesPpoCfg
from xterra_loco.mjlab.rl.runner import XTerraSplitVpiesRunner

from .rl_cfg import _assert_dhav1w_deploy_contract
from .wheel_ff_vpies_rl_cfg import dhav1w_wheel_ff_vpies_ppo_runner_cfg

# ---- both stages ----
_UNLOCK_WHEEL_STD = 0.2
# Actor history W_l (frames, 50 Hz) and the wheel feed-forward's command
# window (frames, <= W_l). 20 frames (0.4 s) for the Raspberry Pi 4B: one
# stride at 3.5 m/s is ~14 frames; the long encoder's time axis goes
# 20 -> 5 -> 5 -> 5. The window was 25 (0.5 s) with 50 frames.
_HISTORY_LONG = 20
_WHEEL_FF_WINDOW = 20

# ---- stage 1 ----
# The soft-lock ramp ends at iteration 2800; ~3200 more at the final lock.
_SOFTLOCK_MAX_ITERATIONS = 6000
_SOFTLOCK_STD_CAP = 1.0  # upper end of std_range (init stays 0.6)
_LEG_STD_FLOOR = (0.6, 600, 1200)  # floor, held until iteration, 0 at iteration

# ---- stage 2 (unused in stage 1: cap 0 with the wheels locked) ----
_SPLIT_CAP = 32.0  # rad/s
_WHEEL_TARGET_MAX = 45.0  # rad/s, soft limit on feed-forward + head (the env clip)
_WHEEL_TARGET_KNEE = 40.0  # rad/s, identity below (the free-spin speed)
_UNLOCKED_STD_CAP = 0.5
_LEG_LR_SCALE = 0.3


class Dhav1wSplitVpiesRunner(XTerraSplitVpiesRunner):
    """Split-head VPIES runner that asserts the dhav1w deploy contract at startup."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        _assert_dhav1w_deploy_contract(env)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


def dhav1w_split_vpies_softlock_ppo_runner_cfg(
    wheels_locked: bool,
    entropy_coef: float = 0.002,
    std_cap: float = _SOFTLOCK_STD_CAP,
    init_std: float = 0.6,
    learning_rate: float = 1.0e-3,
) -> RslRlOnPolicyRunnerCfg:
    """Split-head VPIES runner cfg; PPO defaults are stage 1's (see the module docstring)."""
    cfg = dhav1w_wheel_ff_vpies_ppo_runner_cfg(
        entropy_coef=entropy_coef,
        std_cap=std_cap,
        init_std=init_std,
        learning_rate=learning_rate,
    )
    cfg.actor = SplitVpiesActorCfg(
        **{k: v for k, v in vars(cfg.actor).items() if k != "class_name"},
        wheels_locked=bool(wheels_locked),
        unlock_wheel_std=_UNLOCK_WHEEL_STD,
    )
    cfg.actor.history_long = _HISTORY_LONG
    cfg.actor.wheel_ff_window = _WHEEL_FF_WINDOW
    cfg.algorithm = SplitVpiesPpoCfg(
        **{k: v for k, v in vars(cfg.algorithm).items() if k != "class_name"},
        leg_std_floor=_LEG_STD_FLOOR,
    )
    cfg.experiment_name = "mjlab/dhav1w_split_vpies"
    cfg.max_iterations = _SOFTLOCK_MAX_ITERATIONS
    return cfg


def dhav1w_split_vpies_softlock_warm_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Stage 1 runner cfg for a soft-lock phase warm-started from an earlier
    one: no leg std floor (it would push the donor's std back up to 0.6)."""
    cfg = dhav1w_split_vpies_softlock_ppo_runner_cfg(wheels_locked=True)
    assert isinstance(cfg.algorithm, SplitVpiesPpoCfg)
    cfg.algorithm.leg_std_floor = (0.0, 0, 0)
    return cfg


def dhav1w_split_vpies_unlocked_ppo_runner_cfg(
    entropy_coef: float = 0.002,
    std_cap: float = _UNLOCKED_STD_CAP,
    learning_rate: float = 1.0e-3,
    leg_lr_scale: float = _LEG_LR_SCALE,
) -> RslRlOnPolicyRunnerCfg:
    """Stage 2 runner cfg: wheels unlocked (see the module docstring)."""
    cfg = dhav1w_split_vpies_softlock_ppo_runner_cfg(
        wheels_locked=False,
        entropy_coef=entropy_coef,
        std_cap=std_cap,
        init_std=std_cap,
        learning_rate=learning_rate,
    )
    assert isinstance(cfg.actor, SplitVpiesActorCfg)
    assert isinstance(cfg.algorithm, SplitVpiesPpoCfg)
    cfg.actor.split_cap = _SPLIT_CAP
    cfg.actor.wheel_target_max = _WHEEL_TARGET_MAX
    cfg.actor.wheel_target_knee = _WHEEL_TARGET_KNEE
    cfg.algorithm.leg_lr_scale = float(leg_lr_scale)
    cfg.algorithm.leg_std_floor = (0.0, 0, 0)
    return cfg
