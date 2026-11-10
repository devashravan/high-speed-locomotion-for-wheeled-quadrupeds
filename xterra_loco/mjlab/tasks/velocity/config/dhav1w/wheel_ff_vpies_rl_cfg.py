"""RL config for the DHAV-1W VPIES actor with a skid-steer wheel feed-forward.

Builds on :func:`.vpies_rl_cfg.dhav1w_vpies_ppo_runner_cfg` and swaps only the
actor cfg for ``WheelFFVpiesActorCfg`` (``rl/wheel_ff_vpies.py``), with the
wheel geometry and action scale taken from ``dhav1w_constants``. Algorithm
(``VpiesPPO``), runner (``Dhav1wVpiesRunner``), critic and the per-phase PPO
arguments are VPIES's, so a comparison against the VPIES tasks differs only in
the feed-forward.

The feed-forward is torque-compensated (``rl/wheel_ff_vpies.py``): the wheel
is a velocity loop with gain ``WHEEL_DAMPING`` (0.5), which pushes only by
lagging its target, so the target adds the rolling torque (joint friction +
rolling resistance + joint damping) and a skid-steer turn torque, each divided
by that gain. Without it the first run (2026-11-10_21-02-23) rolled at 0.26 m/s
on a 0.5 m/s command and did not turn at all.

The feed-forward gain is fixed at 1 (no ramp): train from scratch. Do not
warm-start a plain VPIES checkpoint into it (the strict load refuses, since the
feed-forward buffers are missing). Architecture change: commit the config with
the checkpoint it produced (README section 1).
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import (
    DHAV1W_MASS,
    DHAV1W_WHEEL_ACTION_SCALE,
    DHAV1W_WHEEL_HALF_TRACK,
    DHAV1W_WHEEL_RADIUS,
    EVAL_COLLISION,
    WHEEL_DAMPING,
    WHEEL_JOINT_DAMPING,
    WHEEL_JOINT_FRICTIONLOSS,
    WHEEL_MAX_SPEED,
    WHEEL_NO_LOAD_SPEED,
)
from xterra_loco.mjlab.rl.config import WheelFFVpiesActorCfg

from .vpies_rl_cfg import dhav1w_vpies_ppo_runner_cfg

# Rolling resistance per wheel: the evaluator contact's rolling friction (m)
# x a quarter of the robot's weight. 0.01 x 56.2 N = 0.56 N m.
_ROLLING_FRICTION_M = next(f[2] for k, f in EVAL_COLLISION.friction.items() if "wheel" in k)
_WHEEL_ROLL_TORQUE = WHEEL_JOINT_FRICTIONLOSS + _ROLLING_FRICTION_M * DHAV1W_MASS * 9.81 / 4.0
# Skid-steer turn torque per wheel (N m), sized to never overshoot on the
# slipperiest randomised surface; the head adds the rest where grip is higher.
# MuJoCo, legs held at the stance, turn rate / command (wz 1 in place, wz 0.3
# in place, vx 1 wz 1, vx 2 wz 0.5):
#   2.0 N m: mu 0.25 -> 0.62 1.05 0.58 0.99; mu 0.8 -> 0 0 0.27 0.57;
#            mu 1.5 -> 0 0 0.15 0.38
#   3.0 N m overshoots on mu 0.25 (1.76x at wz 0.3, 1.46x at 2 m/s), 6.0 by
#   1.5x; overshooting on a slippery floor spins the robot.
_WHEEL_TURN_TORQUE = 2.0
_WHEEL_TURN_WZ_REF = 0.5  # rad/s: tanh(wz / 0.5) is 76 % at 0.5, 96 % at 1
_WHEEL_FADE_SPEED = 1.0  # rad/s (0.086 m/s) of wheel speed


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
        # Torque compensation: the wheel's velocity loop only pushes by lagging.
        wheel_ff_total_max_speed=WHEEL_NO_LOAD_SPEED,
        wheel_ff_kd=WHEEL_DAMPING,
        wheel_ff_roll_torque=_WHEEL_ROLL_TORQUE,
        wheel_ff_roll_damping=WHEEL_JOINT_DAMPING,
        wheel_ff_fade_speed=_WHEEL_FADE_SPEED,
        wheel_ff_turn_torque=_WHEEL_TURN_TORQUE,
        wheel_ff_turn_wz_ref=_WHEEL_TURN_WZ_REF,
    )
    cfg.experiment_name = "mjlab/dhav1w_wheel_ff_vpies"
    return cfg
