"""dhav1w ``phase16i`` env: p16h_1400 continued on the Phase16h env. See ``docs/phase16i.md``.

p16h_1400 tracks every commanded speed closely but its legs are still up to ~3 m/s (wheels only,
including yaw, which it turns poorly), it holds a locked stance at launch, and it sends a calf
command on the first steps before the run, so the body dips at the start. Changes:

1. Legs at every speed: 16h's stride reference extended down to 0.3 m/s (a walking trot that grows
   into member A's 4.2 Hz sprint stride), gated by |vx| + 0.6 |wz| so turns are stepped; and a soft
   low-speed wheel cap (2.5 rad/s + 60 % of the speed at 1 m/s, no cap from 3.5 m/s) so the legs
   have to carry part of the speed -- what gave p16d its good leg yaw.
2. No stance lock at launch: 16h's leg lock off, the launch stance band x6 -> x1.5; only the body's
   bob and pitch / roll rate are damped for 1 s. The legs may move right after the run starts.
3. Quiet legs before the run: leg target changes cost from the first step until the launch, and for
   0.15 s after it (no instant calf command at the start). The pre-run stand lock is lighter (-1).
4. Trunk parallel to the ground: tilt against the terrain's mean normal beyond 2 deg (-8), in place
   of 16h's level-to-gravity term.
5. Speed: flat cap 6.5 m/s (16h 6.0); the stability exam raises it 0.25 m/s at a time up to 7.5 while
   falls and shortfall stay low, and lowers it (never below 6.5) when they do not.
Wheel terms, reverse lane and everything else stay as in 16h.
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase16i as p16i

from .phase16h_env_cfg import STRIDE_JOINTS_16H, WHEELS_16H, dhav1w_phase16h_env_cfg


VX_START_16I = 6.5      # flat speed cap at the start (16h: 6.0)
VX_TOP_16I = 7.5        # highest flat cap the stability exam may raise it to (deploy lin_vel_x top)


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def dhav1w_phase16i_env_cfg(play: bool = False, stage: int | None = None,
                            history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase16h_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards
    wheels = SceneEntityCfg("robot", joint_names=WHEELS_16H, preserve_order=True)

    # ================= 1. legs at every speed and in turns =================
    R["gait_ref"].weight = 0.0                                          # replaced by the extended reference
    R["gait_ref16i"] = RewardTermCfg(
        func=p16i.gait_ref16i, weight=_f("XT16I_GAIT_W", 2.5),
        params={"joint_cfg": SceneEntityCfg("robot", joint_names=STRIDE_JOINTS_16H, preserve_order=True),
                "command_name": "twist_target", "k_yaw": _f("XT16I_K_YAW", 0.6), "v_on": 0.2, "v_full": 0.5,
                "tau_s": 0.5, "f_sigma": 0.6, "w_freq": 0.3})
    R["wheel_share"] = RewardTermCfg(
        func=p16i.wheel_share16i, weight=_f("XT16I_SHARE_W", -1.0),
        params={"wheel_cfg": wheels, "command_name": "twist_target", "w0": _f("XT16I_SHARE_W0", 2.5),
                "share_lo": _f("XT16I_SHARE_LO", 0.6), "v_lo": 1.0, "v_hi": _f("XT16I_SHARE_V_HI", 3.5),
                "scale": 5.0})

    # ================= 2. no stance lock at launch =================
    R["launch_lock"].weight = 0.0
    R["stance_band"].params = {**R["stance_band"].params, "launch_gain": _f("XT16I_LAUNCH_GAIN", 1.5)}
    R["launch_damp"] = RewardTermCfg(
        func=p16i.launch_damp16i, weight=_f("XT16I_DAMP_W", -1.0),
        params={"command_name": "twist", "window_s": 1.0, "vz_scale": 0.15, "w_scale": 0.5})

    # ================= 3. quiet legs before the run =================
    R["leg_quiet"] = RewardTermCfg(
        func=p16i.leg_quiet16i, weight=_f("XT16I_QUIET_W", -0.5),
        params={"command_name": "twist", "after_s": _f("XT16I_QUIET_AFTER", 0.15), "rate_scale": 0.02})
    R["stand_lock"].weight = _f("XT16I_STAND_W", -1.0)

    # ================= 4. trunk parallel to the ground =================
    R["body_level"].weight = 0.0
    R["surface_level"] = RewardTermCfg(
        func=p16i.surface_level16i, weight=_f("XT16I_LEVEL_W", -8.0),
        params={"sensor_name": "terrain_scan", "deadband_deg": _f("XT16I_LEVEL_DB", 2.0), "max_tilt_deg": 20.0})

    # ================= 5. speed: flat cap 6.5, raised by the exam up to the top =================
    # The speed_levels exam (falls < 10 %, shortfall < 15 % over >= 1000 s scored) promotes the flat
    # cap by 0.25 m/s at a time from 6.5 up to the top (7.5); falls demote it, never below 6.5.
    # Rough-tile ceilings stay as in 16h (3-3.5 m/s on blocks / steps / obstacles).
    v0, top = _f("XT16I_VX_START", VX_START_16I), _f("XT16I_VX_TOP", VX_TOP_16I)
    tw = cfg.commands["twist"]
    tw.honest_vx_max = top
    if play:
        return cfg
    tw.stick_max = top + 0.5
    sp = cfg.curriculum["speed_levels"]
    p = sp.params
    sp.params = {**p, "x_max_by_terrain": {"*": top},
                 "seed_by_terrain": {**(p.get("seed_by_terrain") or {}), "flat": v0},
                 "floor_by_terrain": {**(p.get("floor_by_terrain") or {}), "flat": v0},
                 "ceiling_by_terrain": {**(p.get("ceiling_by_terrain") or {}), "flat": top}}
    return cfg
