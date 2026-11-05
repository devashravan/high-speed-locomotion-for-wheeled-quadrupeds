"""E1: the ``new`` env with the forward speed curriculum raised to 6 m/s.

Builds on :func:`.new_env_cfg.dhav1w_new_env_cfg` (E0). No CPG. Only the
command envelope and the terms that scale with it change; robot, actuators,
action scales, actor observations and the deploy contract are untouched.

- ``speed_levels`` (the same ``speed_from_tracking`` term, no second
  curriculum): ``x_max`` 4.0 -> 6.0, judged in four stages
    A  cap < 3.4  rolling regime, E0's thresholds
    B  3.4 - 4.0  around the wheel ceiling (45 rad/s x 0.086 m = 3.87 m/s)
    C  4.0 - 5.0  leg propulsion needed
    D  5.0 - 6.0  relative bar 0.25
  The absolute at-cap error bars grow with the cap (about 10 % of it): E0's
  0.35 m/s is 9 % at 4 m/s but 6 % at 6 m/s.
- Tracking stds sized for the 6 m/s ceiling (same k as E0: 0.4 for x,
  0.27 for xy), progress cap 6.0 at 1.05 x |cmd| (overspeed does not pay).
- Play envelope x up to 6.0.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .new_env_cfg import _TRACK_K, dhav1w_new_env_cfg

X_MAX_HS6 = 6.0

SPEED_STAGES: tuple[dict, ...] = (
    {"upto": 3.4},
    {"upto": 4.0, "max_abs_err_up": 0.40, "max_abs_err_down": 0.60},
    {"upto": 5.0, "max_abs_err_up": 0.50, "max_abs_err_down": 0.75},
    {"upto": 6.0, "promote_err": 0.25, "demote_err": 0.45,
     "max_abs_err_up": 0.60, "max_abs_err_down": 0.90},
)


def dhav1w_hs6_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_new_env_cfg(play=play)
    R = cfg.rewards

    for term, k in (("track_lin_vel_x", _TRACK_K), ("track_avg_lin_vel_xy", 0.27)):
        R[term].params = {**R[term].params, "std_max": k * X_MAX_HS6}
    R["directional_progress"].params = {
        **R["directional_progress"].params,
        "max_progress_rate": X_MAX_HS6,
        "cmd_cap_factor": 1.05,
    }

    if play:
        twist = cfg.commands["twist"]
        lo, hi = twist.ranges.lin_vel_x
        if lo != hi:  # not pinned by XT_PLAY_CMD
            twist.ranges.lin_vel_x = (lo, X_MAX_HS6)
        return cfg

    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "x_max": X_MAX_HS6, "stages": SPEED_STAGES}
    return cfg
