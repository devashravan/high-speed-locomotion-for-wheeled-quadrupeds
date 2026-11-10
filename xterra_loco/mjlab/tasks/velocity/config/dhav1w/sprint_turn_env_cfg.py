"""Sprint5Cap + turning sprints, a strict forward-speed reward and a sprint
range that follows the speed cap.

Why (sprint5cap run ``m3bestv2conts6_sprint5capxml``, model_10000):

1. Straight-line tracking is good (|err| <= 0.08 m/s from 3.0 to 4.0 m/s in
   the hybrid eval), but turning at speed is not: custom eval yaw RMS 0.40
   (``turn_at_speed``) and 0.49 rad/s (``slalom_fast``). The speed exam's
   commands keep their sampled lateral and yaw values, while the sprint lane,
   the only place the leg gait is trained, ran straight ahead. So the cap sat
   at 3.9 with at-cap |err| ~0.45. ``sprint_turn_frac`` 0.5: half the sprint
   envs keep their sampled vy and wz (``max_lat_acc`` 4 m/s^2 still clips the
   yaw rate at speed). Margolis et al. (RSS 2022): what limits fast running is
   the joint (linear, angular) command space, not the forward speed alone.
2. ``track_lin_vel_x`` uses std = 0.4 |cmd| (the adaptive band coefficient is
   never set), so at 4-5 m/s a 0.45 m/s error still pays 92-95 %: nothing
   asks for the last half metre per second. ``track_lin_vel_x_fine`` is the
   same kernel at a fixed std of 0.3 m/s (0.45 m/s error -> 11 %, 0.15 ->
   78 %), weight 1.0, and joins the ``tracking_weights`` curriculum so it
   grows with the cap (HOUND, arXiv 2312.17507). The wide term stays for the
   long-range pull.
3. ``sprint_cap_margin`` 1.0 with ``sprint_range`` (3.5, 6.0): sprint commands
   are U(3.5, min(cap + 1, 6)), 4.9 m/s at cap 3.9 and 6 m/s from cap 5, so
   they stay just beyond what the robot can do instead of a fixed range.

Only commands and rewards change (no network, observation or action change),
so a sprint / sprint5 / sprint5cap checkpoint resumes onto it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint5_capped_env_cfg import dhav1w_sprint5_capped_env_cfg

SPRINT_TURN_FRAC = 0.5
SPRINT_CAP_MARGIN = 1.0
SPRINT_TURN_RANGE = (3.5, 6.0)
FINE_STD = 0.3
FINE_WEIGHT = 1.0


def dhav1w_sprint_turn_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Sprint5Cap with turning sprints, a strict speed reward and a cap-following sprint range."""
    cfg = dhav1w_sprint5_capped_env_cfg(play=play)
    if not play:
        twist = cfg.commands["twist"]
        twist.sprint_turn_frac = SPRINT_TURN_FRAC
        twist.sprint_cap_margin = SPRINT_CAP_MARGIN
        twist.sprint_range = SPRINT_TURN_RANGE

    cfg.rewards["track_lin_vel_x_fine"] = RewardTermCfg(
        func=xr.track_lin_vel_x_percmd_exp, weight=FINE_WEIGHT,
        params={"command_name": "twist", "k": 0.0, "std_min": FINE_STD, "std_max": FINE_STD},
    )
    tw = cfg.curriculum.get("tracking_weights")  # absent in play mode
    if tw is not None:
        tw.params = {**tw.params, "terms": (*tw.params["terms"], "track_lin_vel_x_fine")}
    return cfg
