"""dhav1w ``phase16h`` env: baseline B1 (p1_2159) continued on our Phase16g env. See ``docs/phase16h.md``.

Why our line stops at 4.5-4.9 m/s: rolling gives ~3.1 m/s under the 40 rad/s rule, the rest is leg
stroke, and a fast stroke (big, fast calf rotation) adds to the wheel-JOINT speed, spiking it above
40 at touchdown. Our steep wheel penalties (``wheel_limit`` -10 from 39.5, ``wheel_overspeed`` from
34, the ``wheel_cat`` soft termination from 39) cost p1_2159's stride -55 per step in this env
against +3.8 for p16g_700's small stride, so every run since 16b shrank its stride.

1. Actor input: p1_2159's 6 frames of history (360 inputs).
2. Wheels (member A's terms): the steep limit, the overspeed-from-34 cost and the wheel CaT are off;
   member A's ``wheel_overspeed`` (above 44 rad/s, -0.005) and ``touchdown_rim_match`` (-0.5, the
   cause of the spikes: a rim landing against the ground) replace them. The policy's own 39.5 rad/s
   cap (runner) keeps every wheel TARGET at or under 39.5.
3. Stride frequency and calf rotation: member A's stride as a reference by speed (``gait_ref16h``:
   3.8-4.2 Hz, thigh 0.10-0.20 and calf 0.09-0.26 rad swing from 4 to 6 m/s, started fully by 4),
   weight 2. Our clock / walking-cap terms are off; leg speed and torque costs mild.
4. Stance before and at every run, payload included: a pre-run stand lock (legs, wheels, body),
   the stance band x2 at launch (gain 6; 0.3 while cruising, so member A's stride height is not
   charged), the leg lock x4 (1.0 s), the wheel ramp x2.
5. Speed cap 6 m/s for this phase (flat limit, stick, deploy lin_vel_x); 7 comes next.
6. Reverse: backward lane 15 % of segments; tight tracking from 2.8 m/s.
The teacher anchor (frozen p1_2159, its gait) is in the algorithm (``rl/phase16h_model.py``).
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase10 as p10
from xterra_loco.mjlab.tasks.velocity.mdp import phase16h as p16h

from .phase16g_env_cfg import dhav1w_phase16g_env_cfg

HISTORY_16H = 6
VX_MAX_16H = 6.0
OFF_16H = ("gait_imitation", "gait_clock_contact", "knee_imitation", "thigh_swing", "adaptive_gait",
           "wheel_walk_excess", "walk_track", "knee_activity", "leg_speed_reserve_smooth",
           "wheel_limit")
LEGS = ("FL", "FR", "RL", "RR")
WHEELS_16H = tuple(f"{l}_wheel_joint" for l in LEGS)
STRIDE_JOINTS_16H = tuple(f"{l}_thigh_joint" for l in LEGS) + tuple(f"{l}_calf_joint" for l in LEGS)


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def dhav1w_phase16h_env_cfg(play: bool = False, stage: int | None = None,
                            history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase16g_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards
    wheels = SceneEntityCfg("robot", joint_names=WHEELS_16H, preserve_order=True)

    # ================= 1. p1_2159's actor input =================
    cfg.observations["actor"].history_length = int(_f("XT16H_HISTORY", HISTORY_16H))

    # ================= 2. wheels: member A's terms =================
    for k in OFF_16H:
        if k in R:
            R[k].weight = 0.0
    R.pop("wheel_cat", None)                       # its CaT soft termination fires from 39 rad/s regardless of weight
    R["wheel_overspeed"] = RewardTermCfg(func=p10.wheel_overspeed, weight=_f("XT16H_OVERSPEED_W", -0.005),
                                         params={"wheel_cfg": wheels, "limit": 44.0})
    R["touchdown_rim_match"] = RewardTermCfg(
        func=p16h.touchdown_rim_match16h, weight=_f("XT16H_RIM_W", -0.5),
        params={"sensor_name": "wheels_ground_contact",
                "site_cfg": SceneEntityCfg("robot", site_names=tuple(f"{l}_axle" for l in LEGS), preserve_order=True),
                "wheel_body_cfg": SceneEntityCfg("robot", body_names=tuple(f"{l}_wheel" for l in LEGS), preserve_order=True),
                "wheel_radius": 0.086, "max_slip": 5.0})

    # ================= 3. stride frequency + calf rotation: member A's reference =================
    R["gait_ref"] = RewardTermCfg(
        func=p16h.gait_ref16h, weight=_f("XT16H_GAIT_W", 2.0),
        params={"joint_cfg": SceneEntityCfg("robot", joint_names=STRIDE_JOINTS_16H, preserve_order=True),
                "command_name": "twist_target", "v_on": 3.5, "v_full": 4.0, "tau_s": 0.5, "f_sigma": 0.6,
                "w_freq": 0.3})
    if "leg_speed_reserve" in R:
        R["leg_speed_reserve"].weight = _f("XT16H_LEG_SPEED_ROUGH_W", -1.0)
        R["leg_speed_reserve"].params = {**R["leg_speed_reserve"].params,
                                         "inner_params": {**R["leg_speed_reserve"].params["inner_params"], "u0": 0.9}}
    if "leg_torque_reserve" in R:
        R["leg_torque_reserve"].weight = _f("XT16H_TORQUE_W", -0.5)

    # ================= 4. stance before and at every run =================
    R["stand_lock"] = RewardTermCfg(
        func=p16h.stand_lock16h, weight=_f("XT16H_STAND_W", -2.0),
        params={"leg_cfg": SceneEntityCfg("robot", joint_names=p16h.LEGS_16H), "wheel_cfg": wheels,
                "command_name": "twist", "q_free": 0.10, "q_scale": 0.10, "qd_scale": 0.5, "w_scale": 2.0,
                "vz_scale": 0.05, "wy_scale": 0.2})
    R["stance_band"].weight = _f("XT16H_STANCE_W", -6.0)
    R["stance_band"].params = {**R["stance_band"].params, "launch_gain": _f("XT16H_LAUNCH_GAIN", 6.0),
                               "smooth_gain": _f("XT16H_CRUISE_GAIN", 0.3)}   # strict at launch, not on the stride
    R["launch_lock"].weight = _f("XT16H_LOCK_W", -4.0)
    R["launch_lock"].params = {**R["launch_lock"].params, "window_s": 1.0, "q_free": 0.06}
    R["wheel_ramp"] = RewardTermCfg(
        func=p16h.wheel_ramp16h, weight=_f("XT16H_RAMP_W", -4.0),
        params={"wheel_cfg": wheels, "command_name": "twist", "w0": 4.0, "rate": _f("XT16H_RAMP_RATE", 60.0),
                "window_s": 0.8, "scale": 5.0})

    # ================= 6. reverse + the 3-5 m/s handover =================
    tw = cfg.commands["twist"]
    tw.rel_back_envs = _f("XT16H_BACK", 0.15)
    tw.back_vx_max = 1.2
    R["fast_track"].params = {**R["fast_track"].params, "v_on": _f("XT16H_TRACK_ON", 2.8), "v_full": 3.2}
    R["fast_track"].weight = _f("XT16H_FAST_TRACK_W", 2.5)

    # ================= 5. speed cap 6 m/s =================
    vx = _f("XT16H_VX_MAX", VX_MAX_16H)
    tw.honest_vx_max = vx
    if play:
        return cfg
    tw.stick_max = vx + 0.5
    sp = cfg.curriculum["speed_levels"]
    p = sp.params
    sp.params = {**p, "x_max_by_terrain": {"*": vx},
                 "floor_by_terrain": {k: min(float(v), vx) for k, v in (p.get("floor_by_terrain") or {}).items()},
                 "ceiling_by_terrain": {k: min(float(v), vx) for k, v in (p.get("ceiling_by_terrain") or {}).items()}}
    return cfg
