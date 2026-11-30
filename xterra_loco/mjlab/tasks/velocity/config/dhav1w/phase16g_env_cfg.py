"""dhav1w ``phase16g`` env: p16f_500 continued. See ``docs/phase16g.md`` and ``mdp/phase16g.py``.

Built on the Phase16f env (wheel cap 39.5 + hard penalty at 40, rough-tile slow lane, launch lane,
blocks floor, and everything from 16b-16e), so p16f_500's network and speed grid carry over. Changes:

1. Stance at the start and at every launch: the ride height may not drop more than 1.5 cm below
   the stance it had when the command stepped up (x4 for 2 s), the leg joints stay near their
   launch-time angles for 0.8 s (no folding while the wheels spin up), vertical speed and pitch
   rate cost then, wheel action jumps cost in the first second, and standing it may not rise.
2. Speed from the legs, sprint-reference gait: the gait clock slows to the sprint reference's frequencies at speed
   (f = clip(1.8 + 0.25 |vx|, 2.0, 3.4) Hz: same as before up to ~2 m/s, 3.05 Hz at 5, 3.4 at >= 6.4;
   was 1.6 + 0.4 |vx| -> 4.0 Hz at 6), the stride reference asks the legs for what the wheels cannot
   give (wheels' real top 35 rad/s, not 38), thigh swing amplitude is rewarded up to the sprint reference's
   (0.20 rad std at >= 5 m/s), the leg joint speed cost is relaxed on smooth tiles (0.95 of rated,
   -1) and kept strict on rough ones (0.8, -3).
3. A high command means "go faster" on flat: there the observed command is the rewarded one
   (flat limit 7 m/s), and speed is tracked within 0.5 m/s above 3.5 m/s.
4. Strict on the tiles we fail: rough-tile slow lane on 70 % of forward segments (was 60 %),
   more blocks / steps / bars, actuator delay 10-40 ms (was 5-35; the 30 ms latency run
   self-collides).
"""

from __future__ import annotations

import dataclasses
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase16g as p16g
from xterra_loco.mjlab.tasks.velocity.mdp.rewards import action_rate_l2_term

from .phase16f_env_cfg import dhav1w_phase16f_env_cfg

GAIT_FREQ_16G = (1.8, 0.25, 2.0, 3.4)        # (f0, k, f_min, f_max): f = clip(f0 + k |vx|, f_min, f_max) Hz
WHEEL_TERMS = ("Vel_FL", "Vel_FR", "Vel_RL", "Vel_RR")
SHARES_16G = {"flat": 0.36, "random_rough": 0.10, "obstacles": 0.05, "steps": 0.06, "curbs": 0.06,
              "blocks": 0.14, "ridges": 0.08, "rubble": 0.06, "washboard": 0.05, "waves": 0.04}


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def gait_freq16g() -> tuple[float, float, float, float]:
    return (GAIT_FREQ_16G[0], GAIT_FREQ_16G[1], GAIT_FREQ_16G[2], _f("XT16G_F_MAX", GAIT_FREQ_16G[3]))


def dhav1w_phase16g_env_cfg(play: bool = False, stage: int | None = None,
                            history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase16f_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards
    thighs = SceneEntityCfg("robot", joint_names=p16g.THIGHS_16G, preserve_order=True)

    # ================= command: honest flat, launch detection, sprint-reference clock =================
    tw = p16g.upgrade_to_phase16g_command(
        cfg, rel_rough_envs=_f("XT16G_ROUGH", 0.7), rel_launch_envs=_f("XT16G_LAUNCH", 0.35),
        honest_flat=bool(int(_f("XT16G_HONEST", 1))), honest_vx_max=_f("XT16G_VX_MAX", 7.0),
        jump_min=_f("XT16G_JUMP", 1.5))
    tw.gait_freq = gait_freq16g()

    # ================= 1. stance at the start / at every launch =================
    R["stance_band"] = RewardTermCfg(
        func=p16g.stance_band16g, weight=_f("XT16G_STANCE_W", -3.0),
        params={"height_sensor_name": "base_clearance", "command_name": "twist", "band": _f("XT16G_BAND", 0.015),
                "scale": 0.03, "launch_s": 2.0, "launch_gain": _f("XT16G_LAUNCH_GAIN", 4.0),
                "h_stance": _f("XT16G_STANCE_H", p16g.STANCE_H_16G), "smooth_gain": 1.0, "up_band": 0.02})
    R["launch_lock"] = RewardTermCfg(
        func=p16g.launch_lock16g, weight=_f("XT16G_LOCK_W", -1.0),
        params={"command_name": "twist", "window_s": _f("XT16G_LOCK_S", 0.8), "q_free": 0.08, "q_scale": 0.10,
                "vz_scale": 0.15, "wy_scale": 0.5})
    R["launch_spinup"] = RewardTermCfg(
        func=p16g.launch_window16g, weight=_f("XT16G_SPINUP_W", -0.05),
        params={"inner": action_rate_l2_term, "inner_params": {"action_term_names": WHEEL_TERMS},
                "command_name": "twist", "window_s": 1.0, "fade": True})

    # ================= 2. legs: sprint-reference stride =================
    for name, func in (("gait_imitation", p16g.gait_imitation16g), ("knee_imitation", p16g.knee_imitation16g)):
        t = R[name]
        t.func = func
        extra = {"wheel_top": _f("XT16G_WHEEL_TOP", 35.0)}
        if name == "gait_imitation":
            extra.update({"v_off0": 7.0, "v_off1": 8.0})
            t.weight = _f("XT16G_IMIT_W", 2.0)
        t.params = {**t.params, **extra}
    R["thigh_swing"] = RewardTermCfg(
        func=p16g.thigh_swing16g, weight=_f("XT16G_SWING_W", 1.5),
        params={"thigh_cfg": thighs, "command_name": "twist_target", "std_lo": 0.05,
                "std_hi": _f("XT16G_SWING_STD", 0.20), "v_lo": 2.0, "v_hi": 5.0, "v_on": 2.0, "v_full": 3.0})
    ls = R.pop("leg_speed_reserve", None)
    if ls is not None:
        R["leg_speed_reserve"] = RewardTermCfg(
            func=p16g.terrain_split16g, weight=_f("XT16G_LEG_SPEED_ROUGH_W", -3.0),
            params={"inner": ls.func, "inner_params": {**ls.params, "u0": 0.8}, "rough": True})
        R["leg_speed_reserve_smooth"] = RewardTermCfg(
            func=p16g.terrain_split16g, weight=_f("XT16G_LEG_SPEED_SMOOTH_W", -1.0),
            params={"inner": ls.func, "inner_params": {**ls.params, "u0": _f("XT16G_LEG_SPEED_U0", 0.95)},
                    "rough": False})

    # ================= 3. speed tracking at the top =================
    R["fast_track"] = RewardTermCfg(
        func=p16g.fast_track16g, weight=_f("XT16G_FAST_TRACK_W", 2.0),
        params={"command_name": "twist_target", "sigma": 0.5, "v_on": 3.0, "v_full": 3.5})

    # ================= 4. latency 10-40 ms =================
    robot = cfg.scene.entities["robot"]
    acts = []
    for a in robot.articulation.actuators:
        if getattr(a, "delay_max_lag", 0) > 0:
            a = dataclasses.replace(a, delay_min_lag=int(_f("XT16G_LAG_MIN", 2)),
                                    delay_max_lag=int(_f("XT16G_LAG_MAX", 8)))
        acts.append(a)
    robot.articulation = dataclasses.replace(robot.articulation, actuators=tuple(acts))

    if play:
        return cfg

    # ================= 3 + 4. flat limit 7, terrain shares =================
    sp = cfg.curriculum["speed_levels"]
    vx_flat = _f("XT16G_VX_MAX", 7.0)
    sp.params = {**sp.params,
                 "floor_by_terrain": {**sp.params.get("floor_by_terrain", {}), "flat": vx_flat},
                 "ceiling_by_terrain": {**sp.params.get("ceiling_by_terrain", {}), "flat": vx_flat}}
    ts = cfg.curriculum.get("terrain_sampler")
    if ts is not None:
        shares = {k: v for k, v in SHARES_16G.items() if k in ts.params["base_shares"]}
        ts.params = {**ts.params, "base_shares": shares, "sprint_shares": None}
    return cfg
