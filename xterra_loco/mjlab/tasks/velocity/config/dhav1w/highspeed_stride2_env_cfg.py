"""dhav1w ``highspeed_stride2`` env: ``highspeed_stride`` + past the 4.7 m/s fall wall.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride2-Dhav1w-Phase3``, for
``--warm_start`` from a ``highspeed_stride_warm`` checkpoint (same network,
observations and actions; deploy contract unchanged). Builds on
:func:`.highspeed_stride_env_cfg._highspeed_stride_env_cfg`.

Why: both ``highspeed_stride`` runs (warm and scratch) ended with the speed cap
frozen at 4.7-4.8 m/s, real at-cap speed ~4.1-4.2 m/s. Tracking was well inside
its bar (rel_err ~0.12 < 0.20); at-cap falls (~12 %) were above the 8 % raise
bar. In MuJoCo the warm run's model_2000 cruises ~4.8 m/s at a 5.5 command
(100 m in 21.76 s) and saturates there.

T1. Speed exam above a 3.4 m/s cap: raise while falls < 15 % (was 8 %), lower
    only above 25 % (was 20 %). Starting cap 4.5 m/s (the donor's level).
T2. Pushes scaled by (1 - 0.5 g) at running commands
    (``speed_scaled_push_impulse``): 75-125 N at g = 1, unchanged below 3.2 m/s
    where the stability gate pushes. Yaw moment and payload unchanged.
T3. More pay for the stride past the ceiling: ``stance_stroke`` 1.0 -> 1.5,
    ``beyond_roll_speed`` 1.5 -> 2.0.
T4. Dash lane 4.0-6.5 -> 4.5-7.0 m/s (the robot already cruises ~4.8).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr

from .highspeed_run_env_cfg import _SPEED_V0, _SPEED_V1
from .highspeed_stride_env_cfg import _highspeed_stride_env_cfg

_X_START = 4.5                 # T1 [m/s]
_FALL_UP_ABOVE = 0.15          # T1
_FALL_DOWN_ABOVE = 0.25        # T1
_PUSH_RELAX = 0.5              # T2
_STROKE_WEIGHT = 1.5           # T3
_BEYOND_ROLL_WEIGHT = 2.0      # T3
_DASH_RANGE = (4.5, 7.0)       # T4


def dhav1w_highspeed_stride2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``highspeed_stride`` + fall-tolerant exam, softer running pushes, more stride pay."""
    cfg = _highspeed_stride_env_cfg(play, x_start=_X_START)
    R = cfg.rewards

    # ================= T3: stride pay =================
    R["stance_stroke"].weight = _STROKE_WEIGHT
    R["beyond_roll_speed"].weight = _BEYOND_ROLL_WEIGHT

    # ================= T2: softer pushes while running =================
    push = cfg.events.get("push_force")  # absent in the play cfg
    if push is not None:
        assert push.func is xdr.horizontal_push_impulse, push.func
        push.func = xdr.speed_scaled_push_impulse
        push.params = {**push.params, "command_name": "twist", "push_relax": _PUSH_RELAX,
                       "v0": _SPEED_V0, "v1": _SPEED_V1}

    # ================= T1, T4: exam and dash lane =================
    if not play:
        cfg.curriculum["speed_levels"].params = {
            **cfg.curriculum["speed_levels"].params,
            "max_fall_frac_up_above": _FALL_UP_ABOVE,
            "min_fall_frac_down_above": _FALL_DOWN_ABOVE,
        }
        cfg.commands["twist"].dash_range = _DASH_RANGE

    return cfg
