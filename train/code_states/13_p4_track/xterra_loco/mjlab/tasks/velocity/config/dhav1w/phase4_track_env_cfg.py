"""dhav1w ``phase4_track`` env: one velocity tracker on the problem statement's terrain.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Track``. Builds on
:func:`.phase3_safe_env_cfg.dhav1w_phase3_safe_env_cfg` and removes what the Sprint .. Robust
runs added for the dash time and the obstacle course. Obs groups, actions and the actor are
unchanged, so any checkpoint of the lineage warm-starts into it (``--warm_start``: weights only,
fresh curricula).

Why (docs/rethink_2026-11-13.md, 2026-11-13): the submitted policy fell and self-collided on
xTerra's check, and measured on their evaluator it

* does not track the command above 3 m/s: 3.0 -> 2.94, 3.5 -> 5.27, 4.0 -> 5.81, 5.0 -> 5.94,
  8.0 -> 5.52 m/s. ``sprint_speed`` paid raw speed for any command >= 3.5 and the forward
  kernel's std was 0.4 |cmd| (2 m/s at a 5 m/s command);
* tops out at 6 m/s because the sprint lane, ``sprint_speed`` and ``directional_progress``
  all stop at 6.0. At 5.95 m/s the wheels roll at 3.3 m/s and the stance legs sweep 2.6 m/s;
* fell in 10 % of its training episodes on flat ground and 16-18 % on stairs and obstacles,
  while xTerra's contact said (Discord, 4 Nov) the test is a sprint with a short uneven
  section, and the PS asks for obstacles up to about 10 cm.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES
from .phase3_safe_env_cfg import dhav1w_phase3_safe_env_cfg

_TRACK_X_FLOOR = 6.0
"""Forward cap at the start [m/s]: what the lineage already runs. The cap never goes below it."""
_TRACK_X_MAX = 9.0
"""Forward cap ceiling [m/s]. 8 m/s needs a 4.6 m/s stance sweep on top of the 3.4 m/s the
wheels roll at; with both thigh and knee at no-load speed (zero torque) the sweep is ~8 m/s."""
_TRACK_PROPORTIONS = {"flat": 0.40, "random_rough": 0.25, "hf_pyramid_slope": 0.05,
                      "hf_pyramid_slope_inv": 0.05, "obstacles": 0.25}
"""Spawn shares. Stairs, bars and the drop column are gone (not in the PS)."""
_TRACK_OBSTACLE_HEIGHT = (0.02, 0.10)   # the PS envelope; Course had raised it to 0.20
_TRACK_SLOPE = (0.0, 0.26)              # up to 15 deg (was 26.7)
_TRACK_TARGET_CAPS = {"obstacles": (1.5, 4.0), "random_rough": (4.5, _TRACK_X_MAX)}
"""(start, ceiling) of the target speed on each uneven column [m/s], earned as in Course: the
cap rises 0.25 m/s while the robots on the column's exam tiles fall no more often than on flat."""
_TRACK_CAP_EXAM_ROW = {"obstacles": 9, "random_rough": 10}
_TRACK_K = 0.2
"""Forward tracking std = clip(k |cmd|, 0.25, k x_max). Was 0.4: at a 3.5 m/s command running
5.27 m/s scored exp(-1.6) = 0.20; now exp(-6.4) = 0.002."""
_TRACK_STD_MIN = 0.25
_TRACK_AVG_STD_MAX = 1.2                # the 1 s average kernel stays at 2/3 of the instant one
_TRACK_SPEED_EXAM = {"x_min": _TRACK_X_FLOOR, "x_max": _TRACK_X_MAX, "step": 0.1,
                     "promote_err": 0.05, "demote_err": 0.20,
                     "max_abs_err_up": 0.30, "max_abs_err_down": 0.80,
                     "max_fall_frac_up": 0.05, "min_fall_frac_down": 0.15}
"""The cap rises 0.1 m/s when, over the flat envs commanded above 0.75 x cap, the mean
|v - cmd| is under 5 % of the command and under 0.30 m/s AND under 5 % of those episodes end
in a termination (a fall or, in this task, any self-contact). It drops when the error passes
0.80 m/s or 15 % of them terminate. Sprint had opened these gates to 0.15 falls / 0.50 m/s."""
_TRACK_STRAIGHT_VX = 3.0
"""[m/s] From the rolling limit up a forward command carries no lateral command."""
_TRACK_TURN_BUDGET = 2.0
"""[m/s^2] Target ||v_xy|| x |wz| ceiling (Turn: 1.0, sized for the course's corridor). 0.2 g:
6 m/s with 0.33 rad/s, 2 m/s with the full 1 rad/s. With 10 kg at +14 cm the static rollover
limit of the 0.40 m track is about 3.6 m/s^2."""
_TRACK_DASH_BAND = 0.15
"""Dash envs hold U(0.85, 1.0) x the current cap from the standing start, for the whole episode."""
_TRACK_ROLL_SPEED = 3.3
"""[m/s] Axle speed over the ground in stance at 5.95 m/s (wheels at 38 rad/s)."""
_TRACK_MAX_SWEEP = 5.5
"""[m/s] Paid stance sweep ceiling: x_max - the rolling limit (was 2.0)."""
_TRACK_REMOVED = ("sprint_speed", "wheel_air_time", "riser_lift", "riser_push",
                  "pair_double_lift", "terrain_rise")
"""sprint_speed: raw speed for any command >= 3.5. wheel_air_time: flight paid for itself.
The riser terms and terrain_rise: stairs."""
_TRACK_CLEARANCE = {"d_safe": 0.26, "d_touch": 0.18}
"""Axle-to-axle distance [m] where the wheel-clearance penalty starts / reaches 1 per pair.
Standing: 0.395 m left-right, 0.54 m front-rear. Two wheels can touch from 0.18 m."""


def dhav1w_phase4_track_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Phase3-Safe minus the dash and course machinery: PS terrain, no sprint lane and no
    speed-for-its-own-sake rewards, tighter forward tracking, a forward cap that rises from
    6 to 9 m/s only while tracking and fall fraction at the cap stay low, and a penalty on
    wheels that come close to each other. Self-contact termination, payload corners, pushes
    and the yaw moment are Safe's."""
    cfg = dhav1w_phase3_safe_env_cfg(play=play, stage=stage)

    # ---- terrain: flat, rough to 10 cm, 2-10 cm obstacles, slopes to 15 deg ----
    gen = cfg.scene.terrain.terrain_generator
    subs = {n: dataclasses.replace(gen.sub_terrains[n], proportion=p)
            for n, p in _TRACK_PROPORTIONS.items()}
    subs["obstacles"] = dataclasses.replace(subs["obstacles"],
                                            obstacle_height_range=_TRACK_OBSTACLE_HEIGHT)
    for n in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
        subs[n] = dataclasses.replace(subs[n], slope_range=_TRACK_SLOPE)
    gen.sub_terrains = subs

    # ---- commands: one lane up to the cap; fast = straight; a wider yaw budget ----
    tw = cfg.commands["twist"]
    tw.terrain_target_caps = {n: lo for n, (lo, _hi) in _TRACK_TARGET_CAPS.items()}
    tw.terrain_speed_caps = {}
    tw.terrain_yaw_caps = {}
    tw.turn_accel_budget = _TRACK_TURN_BUDGET
    tw.straight_above_vx = _TRACK_STRAIGHT_VX
    tw.rel_sprint_envs = 0.0
    tw.sprint_turn_frac = 0.0
    if play:
        tw.ranges.lin_vel_x = (-1.0, _TRACK_X_MAX)
    else:
        tw.dash_cap_band = _TRACK_DASH_BAND
        cfg.curriculum["speed_levels"].params = {
            **cfg.curriculum["speed_levels"].params, **_TRACK_SPEED_EXAM,
        }
        caps_term = cfg.curriculum["terrain_target_caps"]
        caps_term.params = {
            **caps_term.params, "caps": dict(_TRACK_TARGET_CAPS),
            "exam_min_row": dict(_TRACK_CAP_EXAM_ROW), "min_progress_by_terrain": {},
        }
        levels = cfg.curriculum["terrain_levels"]
        levels.params = {**levels.params, "promote_ratio_by_terrain": {}}

    # ---- rewards: track the command; nothing pays for speed or flight by itself ----
    R = cfg.rewards
    for name in _TRACK_REMOVED:
        R.pop(name, None)
    R["track_lin_vel_x"].params = {
        **R["track_lin_vel_x"].params, "k": _TRACK_K, "std_min": _TRACK_STD_MIN,
        "std_max": _TRACK_K * _TRACK_X_MAX,
    }
    R["track_avg_lin_vel_xy"].params = {
        **R["track_avg_lin_vel_xy"].params, "k": _TRACK_K, "std_min": _TRACK_STD_MIN,
        "std_max": _TRACK_AVG_STD_MAX,
    }
    R["track_lin_vel_x_lin"].weight = 1.0       # was 0.3 with a 5 m/s support
    R["track_lin_vel_x_lin"].params = {**R["track_lin_vel_x_lin"].params, "scale": _TRACK_X_MAX}
    R["directional_progress"].params = {
        **R["directional_progress"].params, "max_progress_rate": _TRACK_X_MAX,
    }
    R["stance_retraction"].params = {
        **R["stance_retraction"].params, "need_floor": _TRACK_ROLL_SPEED,
        "max_rate": _TRACK_MAX_SWEEP,
    }
    R["wheel_clearance"] = RewardTermCfg(
        func=xr.wheel_clearance, weight=-1.0,
        params={"site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
                **_TRACK_CLEARANCE},
    )
    return cfg
