"""SprintTrotBarrier with the speed exam judged on the policy mean, the speed
barrier from walking speed up, and stance wheels paid more for driving torque.

Why (SprintTrotBarrier run ``m3bestv2conts6_sprinttrotbarrierxml``, resumed at
model_16200): the speed cap rose 4.7 -> 5.1 but sat at 5.0 for 1760 iterations.
Of 196 exams, 178 failed the error bar (at-cap error 0.49-0.68 m/s against
0.50) and 124 the 8 % fall bar, on stochastic rollouts with the leg std grown
0.22 -> 0.30-0.39. In sim2sim the mean policy (model_19000) tracks 5.0 m/s
within 0.06 and reaches 5.23 / 5.29 m/s at 5.5 / 6.0 commands: the exam
measured the exploration noise, not the policy. model_19000 also overshoots
3.0 / 3.5 m/s commands by 0.2 m/s, and its stance wheels still turn at
33-35 rad/s (38 N of thrust), so the legs carry the extra speed.

1. ``speed_levels``: ``exam_env_frac`` 0.1, i.e. 10 % of all envs, spread
   over the flat column (the exam terrain), act with the policy mean and are
   the only ones examined (see :func:`.curriculums.speed_from_tracking`). The
   absolute bars stop scaling with the cap: raise while the mean policy's
   at-cap error is under 0.35 m/s, lower above 0.5 m/s.
2. ``track_lin_vel_x_barrier`` gated from 0.5-1.5 m/s commanded (was 2-3), so
   cruise speeds are charged for overshoot too.
3. ``stance_wheel_headroom`` 1.0 -> 2.0.
4. Heading and turning: from SprintTrotWide (16000-16600) to SprintTrotBarrier
   (18900-19199) ``off_direction`` -0.140 -> -0.166, ``track_ang_vel_z``
   0.48 -> 0.43, at-cap yaw error 47 -> 53 % and low-speed 71 -> 79 % of the
   command; in sim2sim the yaw RMS on ``turn_at_speed`` rose 0.43 -> 0.51 rad/s
   (16200 -> 19000) and on the straight 100 m dash 0.10 -> 0.15. Lateral error
   stayed at 65-73 % of the command. So: ``track_ang_vel_z_barrier`` (-0.1,
   margin 0.3 rad/s), ``track_lin_vel_y_barrier`` (-0.05, margin 0.2 m/s), both
   on every env (a zero command charges drift), and ``off_direction``
   -0.5 -> -1.0.

Only env terms change (no observation, action or network change), so a
SprintTrotBarrier checkpoint resumes onto it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_barrier_env_cfg import dhav1w_sprint_trot_barrier_env_cfg

EXAM_ENV_FRAC = 0.1
EXAM_ABS_ERR_UP = 0.35  # [m/s] mean-policy at-cap error below which the cap may rise
EXAM_ABS_ERR_DOWN = 0.5  # [m/s] ... above which it is lowered
BARRIER_V0, BARRIER_V1 = 0.5, 1.5  # [m/s] commanded |vx| gate
HEADROOM_WEIGHT = 2.0
YAW_BARRIER_WEIGHT = -0.1
YAW_BARRIER_MARGIN, YAW_BARRIER_DELTA = 0.3, 0.2  # [rad/s]
LAT_BARRIER_WEIGHT = -0.05
LAT_BARRIER_MARGIN, LAT_BARRIER_DELTA = 0.2, 0.15  # [m/s]
OFF_DIRECTION_WEIGHT = -1.0


def dhav1w_sprint_trot_exam_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotBarrier + mean-policy speed exam, low-speed barrier, more headroom pay, yaw/lateral barriers."""
    cfg = dhav1w_sprint_trot_barrier_env_cfg(play=play)
    if "speed_levels" in cfg.curriculum:  # play configs drop the curricula
        cfg.curriculum["speed_levels"].params.update(
            exam_env_frac=EXAM_ENV_FRAC,
            max_abs_err_up=EXAM_ABS_ERR_UP, max_abs_err_up_frac=None,
            max_abs_err_down=EXAM_ABS_ERR_DOWN, max_abs_err_down_frac=None,
        )
    cfg.rewards["track_lin_vel_x_barrier"].params.update(v0=BARRIER_V0, v1=BARRIER_V1)
    cfg.rewards["stance_wheel_headroom"].weight = HEADROOM_WEIGHT
    cfg.rewards["track_ang_vel_z_barrier"] = RewardTermCfg(
        func=xr.track_vel_barrier, weight=YAW_BARRIER_WEIGHT,
        params={"command_name": "twist", "axis": "yaw",
                "margin": YAW_BARRIER_MARGIN, "delta": YAW_BARRIER_DELTA},
    )
    cfg.rewards["track_lin_vel_y_barrier"] = RewardTermCfg(
        func=xr.track_vel_barrier, weight=LAT_BARRIER_WEIGHT,
        params={"command_name": "twist", "axis": "y",
                "margin": LAT_BARRIER_MARGIN, "delta": LAT_BARRIER_DELTA},
    )
    cfg.rewards["off_direction"].weight = OFF_DIRECTION_WEIGHT
    return cfg
