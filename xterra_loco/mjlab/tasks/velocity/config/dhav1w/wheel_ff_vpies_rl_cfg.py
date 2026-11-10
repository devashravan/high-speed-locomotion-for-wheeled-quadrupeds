"""RL config for the DHAV-1W VPIES actor with a skid-steer wheel feed-forward.

Builds on :func:`.vpies_rl_cfg.dhav1w_vpies_ppo_runner_cfg` and swaps only the
actor cfg for ``WheelFFVpiesActorCfg`` (``rl/wheel_ff_vpies.py``), with the
wheel geometry and action scale taken from ``dhav1w_constants``. Algorithm
(``VpiesPPO``), runner (``Dhav1wVpiesRunner``), critic and the per-phase PPO
arguments are VPIES's, so a comparison against the VPIES tasks differs only in
the feed-forward.

The feed-forward gain is fixed at 1 (no ramp): train from scratch. Do not
warm-start a plain VPIES checkpoint into it (the strict load refuses, since the
feed-forward buffers are missing). Architecture change: commit the config with
the checkpoint it produced (README section 1).
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import (
    DHAV1W_WHEEL_ACTION_SCALE,
    DHAV1W_WHEEL_HALF_TRACK,
    DHAV1W_WHEEL_RADIUS,
    WHEEL_MAX_SPEED,
)
from xterra_loco.mjlab.rl.config import WheelFFVpiesActorCfg

from .vpies_rl_cfg import dhav1w_vpies_ppo_runner_cfg


def dhav1w_wheel_ff_vpies_ppo_runner_cfg(
    entropy_coef: float = 0.005,
    std_cap: float = 0.6,
    init_std: float = 0.6,
    learning_rate: float = 1.0e-3,
    wheel_ff_gain: float = 1.0,
) -> RslRlOnPolicyRunnerCfg:
    """VPIES + wheel feed-forward runner cfg; PPO defaults are Phase 1's (vpies_rl_cfg.py)."""
    cfg = dhav1w_vpies_ppo_runner_cfg(
        entropy_coef=entropy_coef,
        std_cap=std_cap,
        init_std=init_std,
        learning_rate=learning_rate,
    )
    cfg.actor = WheelFFVpiesActorCfg(
        **{k: v for k, v in vars(cfg.actor).items() if k != "class_name"},
        wheel_ff_gain=float(wheel_ff_gain),
        wheel_half_track=DHAV1W_WHEEL_HALF_TRACK,
        wheel_radius=DHAV1W_WHEEL_RADIUS,
        wheel_action_scale=DHAV1W_WHEEL_ACTION_SCALE[".*_wheel_joint"],
        # The speed the wheel reaches, not the 45 rad/s no-load intercept.
        wheel_ff_max_speed=WHEEL_MAX_SPEED,
    )
    cfg.experiment_name = "mjlab/dhav1w_wheel_ff_vpies"
    return cfg
