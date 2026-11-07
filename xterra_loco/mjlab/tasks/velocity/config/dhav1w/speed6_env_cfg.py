"""The forward speed curriculum raised to 6 m/s, on the V2 and V2Cont envs.

``new_env_cfg`` ends the speed curriculum at 4.0 m/s. This config lets the cap
rise to 6.0 m/s and adjusts what has to scale with it. The speed cap is still
owned by ``speed_from_tracking`` alone (no second speed curriculum); every
change is to commands, rewards and curriculum parameters, none to the robot,
the actions or the observations.

Sources:

* Margolis et al., *Rapid Locomotion via RL* (RSS 2022): widen the command
  range only as the policy masters it, and only within what is physically
  feasible (fast turns at high speed are limited by the sideways acceleration).
* Shin et al., *HOUND* (arXiv 2312.17507): progressive forward range up to
  7 m/s; tracking weights raised as the range grows, because speed-growing
  penalties otherwise make the robot give up tracking; episode continuation and
  a 1 s start ramp (in the V2Cont env).

:func:`apply_speed6` makes these changes; it is applied on top of the V2 env
(:func:`.fall_penalty_env_cfg.dhav1w_velocity_estimator_fall_penalty_env_cfg`)
and of the V2Cont env (:func:`.episode_continuation_env_cfg.dhav1w_episode_continuation_env_cfg`):

1. ``speed_levels``: ``x_max`` 4.0 -> 6.0. The at-cap absolute error bars scale
   with the cap, ``max(0.35, 0.10 cap)`` to promote and ``max(0.50, 0.15 cap)``
   to demote, so they are unchanged up to 3.5 m/s (the resumed 3.3 m/s run
   continues under the same test) and do not tighten to 6% at 6 m/s. Relative
   error (< 20%) and fall (< 8%) gates are unchanged.
2. ``twist.max_lat_acc`` 4.0 m/s^2: yaw commands are clipped to 4.0 / |vx|.
   DHAV-Hy's stance (wheel track 0.396 m, CoM 0.354 m above ground) tips over
   at about g * 0.198 / 0.354 = 5.5 m/s^2; 4.0 leaves a margin and stays below
   the wheels' nominal friction (0.8 g). It binds only above 4 m/s (the yaw
   range is +-1 rad/s), so today's regime is untouched.
3. ``tracking_weight_from_speed_cap``: track_lin_vel_x, track_lin_vel_x_lin and
   track_ang_vel_z weights x(1 + 0.5 * progress), progress = 0 at a 3.4 m/s cap
   (the wheels' rolling limit) and 1 at 6 m/s.
4. Speed-sized reward kernels moved to the 6 m/s ceiling as ``new_env_cfg``
   sizes them for 4.0: track_lin_vel_x ``std_max`` 0.4 x 6, track_avg_lin_vel_xy
   ``std_max`` 0.27 x 6, directional_progress ``max_progress_rate`` 6 (so
   running faster than commanded never pays; CLAUDE.md 4.1.4).
5. Play range x up to 6 m/s.

Physics: the wheels top out at 45 rad/s x 0.086 m = 3.87 m/s (about 3.44 m/s
under load). Above that the cap rises only if the policy finds leg-assisted
propulsion; the curriculum will not promote a cap the robot cannot track.
``bad_root_state`` (12 m/s) stays above the new ceiling.

Only the env changes, so an M3bEst / V2 / V2Cont checkpoint resumes onto it
(the 3.3 m/s cap is restored and keeps rising from there).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

from .episode_continuation_env_cfg import dhav1w_episode_continuation_env_cfg
from .fall_penalty_env_cfg import dhav1w_velocity_estimator_fall_penalty_env_cfg

X_MAX = 6.0
MAX_LAT_ACC = 4.0
TRACK_K = 0.4  # new_env_cfg._TRACK_K
TRACKING_TERMS = ("track_lin_vel_x", "track_lin_vel_x_lin", "track_ang_vel_z")


def apply_speed6(cfg: ManagerBasedRlEnvCfg, play: bool) -> ManagerBasedRlEnvCfg:
    """Raise the speed curriculum of ``cfg`` to 6 m/s (changes 1-5 above)."""
    R = cfg.rewards
    R["track_lin_vel_x"].params = {**R["track_lin_vel_x"].params, "std_max": TRACK_K * X_MAX}
    R["track_avg_lin_vel_xy"].params = {**R["track_avg_lin_vel_xy"].params, "std_max": 0.27 * X_MAX}
    R["directional_progress"].params = {**R["directional_progress"].params, "max_progress_rate": X_MAX}
    twist = cfg.commands["twist"]
    twist.max_lat_acc = MAX_LAT_ACC
    if play:
        twist.ranges.lin_vel_x = (twist.ranges.lin_vel_x[0], X_MAX)
        return cfg

    speed = cfg.curriculum["speed_levels"]
    speed.params = {
        **speed.params,
        "x_max": X_MAX,
        "max_abs_err_up_frac": 0.10,
        "max_abs_err_down_frac": 0.15,
    }
    cfg.curriculum["tracking_weights"] = CurriculumTermCfg(  # after speed_levels
        func=curriculums.tracking_weight_from_speed_cap,
        params={"terms": TRACKING_TERMS, "cap_ref": 3.4, "cap_full": X_MAX, "gain": 0.5},
    )
    return cfg


def dhav1w_speed6_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """V2Cont env (fall penalty + episode continuation) at 6 m/s."""
    return apply_speed6(dhav1w_episode_continuation_env_cfg(play=play), play)


def dhav1w_fall_penalty_speed6_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """V2 env (fall penalty, no continuation) at 6 m/s."""
    return apply_speed6(dhav1w_velocity_estimator_fall_penalty_env_cfg(play=play), play)
