"""dhav1w ``phase16d`` env: p16c_2200 continued. See ``docs/phase16d.md`` and ``mdp/phase16d.py``.

Built on the Phase16c env (walking cap, gait terms, low-speed lane, 38 rad/s wheel cap, posture,
turning lane), so p16c_2200's network, terrains and speed grid carry over. Changes:

1. Backward + walking speed: the policy's wheel cap relaxed (4 rad/s up to 1.5 m/s -> 38 at
   3.0 m/s) and floored at 15 rad/s backward (``rl/phase16d_model.py``); an 8 % backward lane
   (-0.3 .. -1.2 m/s); vx tracking paid on its own in the walking band (``walk_track``).
2. Posture: support centred under the COM (``support_centre``); rear wheels may trail their hips by
   8 cm (was 15), front wheels sit at most 6 cm behind theirs at speed (was 12); the leading
   grounded axle at least 16 cm ahead of the base (was 12).
3. Knees: calf swing amplitude rewarded (``knee_activity``) and the reference's calf trajectory
   tracked on its own (``knee_imitation``); swing lift 6 cm.
4. Speed: ceiling 7 m/s on every terrain (deploy lin_vel_x 7); the gait reference guides strides up
   to 6.5 m/s (faded 6.5 -> 7.5, was 5.5 -> 7); stride / push rewards up (touchdown reach, stance
   stroke, beyond-roll speed); the wheel speed cost starts at 36 rad/s (was 34), CaT at 38.5
   (was 37), policy cap 38: every wheel stays under XTerra's 40.
5. Yaw hold (the off-track failures): half of the straight segments are line-hold segments driven by
   the evaluator's own line driver from a random heading / lateral offset; the turning lane runs
   up to 4.5 m/s (was 2.5; the yaw target stays under 4 m/s^2 / |vx|) on 18 % of segments; yaw-rate
   error priced from 2 m/s (``yaw_follow``); the straight-line rewards doubled.
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase16d as p16d

from .phase10_env_cfg import WHEELS
from .phase16c_env_cfg import dhav1w_phase16c_env_cfg

CALVES = tuple(f"{leg}_calf_joint" for leg in ("FL", "FR", "RL", "RR"))
VX_MAX_16D = 7.0            # m/s, every terrain (deploy lin_vel_x)


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def dhav1w_phase16d_env_cfg(play: bool = False, stage: int | None = None,
                            history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase16c_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards
    wheels = SceneEntityCfg("robot", joint_names=WHEELS, preserve_order=True)
    calves = SceneEntityCfg("robot", joint_names=CALVES, preserve_order=True)
    axles = R["behind_hip"].params["site_cfg"]
    v_on, v_full = 0.3, 0.6

    # ================= 1. backward + walking speed =================
    tw = p16d.upgrade_to_phase16d_command(
        cfg, rel_back_envs=_f("XT16D_BACK", 0.08), back_vx_min=0.3, back_vx_max=_f("XT16D_BACK_VX", 1.2),
        rel_line_envs=_f("XT16D_LINE", 0.5), line_yaw0=_f("XT16D_LINE_YAW0", 0.26), line_y0=_f("XT16D_LINE_Y0", 0.6))
    R["wheel_walk_excess"] = RewardTermCfg(
        func=p16d.wheel_walk_excess16d, weight=_f("XT16D_WALK_W", -1.0),
        params={"wheel_cfg": wheels, "command_name": "twist", "margin": 2.0, "scale": 4.0})
    R["walk_track"] = RewardTermCfg(
        func=p16d.walk_track16d, weight=_f("XT16D_WALK_TRACK_W", 1.5),
        params={"command_name": "twist", "sigma": 0.4, "v_lo": 0.3, "v_hi": 2.5})

    # ================= 2. posture: support under the COM =================
    R["support_centre"] = RewardTermCfg(
        func=p16d.support_centre16d, weight=_f("XT16D_CENTRE_W", -10.0),
        params={"site_cfg": axles, "command_name": "twist_target", "deadband": _f("XT16D_CENTRE_DB", 0.03)})
    bh = R["behind_hip"]
    bh.params = {**bh.params, "rear_back": _f("XT16D_REAR_BACK", 0.08),
                 "front_back_fast": _f("XT16D_FRONT_BACK_FAST", 0.06)}
    fs = R["front_support"]
    fs.params = {**fs.params, "x_min": _f("XT16D_FRONT_X", 0.16)}
    if "front_avg" in R:
        R["front_avg"].params = {**R["front_avg"].params, "avg_back": _f("XT16D_AVG_BACK", 0.03)}

    # ================= 3. knees =================
    R["knee_activity"] = RewardTermCfg(
        func=p16d.knee_activity16d, weight=_f("XT16D_KNEE_ACT_W", 1.0),
        params={"calf_cfg": calves, "motion_command": "twist_target", "target_std": _f("XT16D_KNEE_STD", 0.12),
                "v_on": v_on, "v_full": v_full})
    R["knee_imitation"] = RewardTermCfg(
        func=p16d.knee_imitation16d, weight=_f("XT16D_KNEE_IMIT_W", 1.0),
        params={"ref_command": "twist_ref", "clock_command": "twist", "motion_command": "twist_target",
                "v_on": v_on, "v_full": v_full, "lift_min": _f("XT16D_LIFT", 0.06)})
    R["gait_imitation"] = RewardTermCfg(
        func=p16d.gait_imitation16d, weight=_f("XT16D_IMIT_W", 1.5),
        params={"ref_command": "twist_ref", "clock_command": "twist", "motion_command": "twist_target",
                "v_on": v_on, "v_full": v_full, "lift_min": _f("XT16D_LIFT", 0.06)})

    # ================= 4. speed: legs push harder, wheels to 36 =================
    for name, w in (("touchdown_reach", 4.0), ("stance_stroke", 3.0), ("beyond_roll_speed_linear", 3.5)):
        if name in R:
            R[name].weight = _f(f"XT16D_{name.upper()}_W", w)
    if "touchdown_reach" in R:
        R["touchdown_reach"].params = {**R["touchdown_reach"].params, "ahead_max": 0.20}
    R["wheel_overspeed"].params = {**R["wheel_overspeed"].params, "soft": _f("XT16D_WHEEL_SOFT", 36.0)}
    R["wheel_cat"].params = {**R["wheel_cat"].params, "hard": _f("XT16D_WHEEL_HARD", 38.5)}

    # ================= 5. yaw hold: steer back to the line at speed, on every terrain =================
    tw.turn_vx_max = _f("XT16D_TURN_VX", 4.5)
    tw.rel_turn_envs = _f("XT16D_TURN", 0.18)
    R["yaw_follow"] = RewardTermCfg(
        func=p16d.yaw_follow16d, weight=_f("XT16D_YAW_FOLLOW_W", -2.0),
        params={"command_name": "twist_target", "deadband": 0.1, "v_on": 2.0, "v_full": 3.0})
    if "straight_line_hold" in R:
        R["straight_line_hold"].weight = _f("XT16D_LINE_HOLD_W", 4.0)
    if "straight_yaw_rate" in R:
        R["straight_yaw_rate"].weight = _f("XT16D_STRAIGHT_YAW_W", -4.0)

    vx_max = _f("XT16D_VX_MAX", VX_MAX_16D)
    if not play:
        tw.stick_max = vx_max + 0.5
        speed = cfg.curriculum["speed_levels"]
        speed.params = {**speed.params, "x_max_by_terrain": {"*": vx_max}}
    return cfg
