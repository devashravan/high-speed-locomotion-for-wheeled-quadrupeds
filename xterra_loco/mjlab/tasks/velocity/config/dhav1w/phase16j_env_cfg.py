"""dhav1w ``phase16j`` env: p16i_1000 continued on the Phase16i env. See ``docs/phase16j.md``.

p16i_1000 is the deployable p16i (Blade Runner 143/150, ladder 44/44, launch 34/34, all pushes) and
uses legs and wheels together at low speed and in yaw. What it lacks:

1. Speed: it holds 4.8 m/s at a 6 m/s command (p16i_100: 5.7) with a smaller stride (thigh std 0.12,
   calf 0.19 vs 0.18 / 0.25). The runner anchors its LEG actions to p16i_100 while running fast and
   straight (``DualAnchorPPO``); the stride reference, low-speed wheel cap and an anchor to
   p16i_1000 itself below 3 m/s stay, so the low-speed gait does not fall back to pure rolling.
2. Torque: p16i_100's stride saturates the leg motors 33 % of the time at 6 m/s (p16i_1000: 6 %);
   the leg torque reserve is raised (-0.5 -> -2, from 85 % of the available torque).
3. Nose dip before the run: it stands ~10 deg nose-down (front legs folded) and snaps level at
   launch. ``prerun_level16j`` levels the trunk before the run and through the first second of
   it; the launch lane's standing hold is longer so standing is trained.
4. Yaw: steps lifted higher (up to 6 cm, ``turn_lift16j``) and smoother (``turn_smooth16j``).
5. Speed cap: flat 6.5 m/s, raised by the stability exam 0.1 m/s at a time up to 7.0 (deploy
   lin_vel_x top 7.0); never below 6.5.
6. Ride height: it runs at 47-49 cm (stands 42.4, member A all_obj runs 43.7). Above 45 cm costs while
   running on smooth ground (``ride_cap16j``), trunk bounce costs (``run_bounce16j``); 16g's stance band
   keeps it >= ~41.5 cm, so the legs keep room for the stride.
Everything else (stance, launch, quiet legs, level-to-surface, wheel terms) stays as in 16i.
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase16j as p16j

from .phase16h_env_cfg import LEGS
from .phase16i_env_cfg import dhav1w_phase16i_env_cfg


VX_START_16J = 6.5      # flat speed cap at the start
VX_TOP_16J = 7.0        # highest flat cap (deploy lin_vel_x top)


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def dhav1w_phase16j_env_cfg(play: bool = False, stage: int | None = None,
                            history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase16i_env_cfg(play=play, stage=stage, history=history)
    v0, top = _f("XT16J_VX_START", VX_START_16J), _f("XT16J_VX_TOP", VX_TOP_16J)
    cfg.commands["twist"].honest_vx_max = top
    R = cfg.rewards

    # ================= 2. torque: stay inside the leg motors' torque-speed region =================
    R["leg_torque_reserve"].weight = _f("XT16J_TORQUE_W", -2.0)
    R["leg_torque_reserve"].params = {**R["leg_torque_reserve"].params, "u0": _f("XT16J_TORQUE_U0", 0.85)}

    # ================= 3. level trunk before the run and through the launch =================
    R["prerun_level"] = RewardTermCfg(
        func=p16j.prerun_level16j, weight=_f("XT16J_PRELEVEL_W", -3.0),
        params={"command_name": "twist", "free_deg": _f("XT16J_PRELEVEL_FREE", 1.0), "scale_deg": 3.0,
                "launch_s": 1.0})

    # ================= 4. yaw: higher, smoother steps =================
    wheel_bodies = SceneEntityCfg("robot", body_names=tuple(f"{l}_wheel" for l in LEGS), preserve_order=True)
    R["turn_lift"] = RewardTermCfg(
        func=p16j.turn_lift16j, weight=_f("XT16J_LIFT_W", 1.5),
        params={"sensor_name": "wheels_ground_contact", "wheel_cfg": wheel_bodies, "command_name": "twist_target",
                "wz_on": 0.3, "wz_full": 0.8, "vx_max": 2.0, "h_target": _f("XT16J_LIFT_H", 0.06)})
    R["turn_smooth"] = RewardTermCfg(
        func=p16j.turn_smooth16j, weight=_f("XT16J_SMOOTH_W", -0.1),
        params={"command_name": "twist_target", "wz_on": 0.3, "wz_full": 0.8, "vx_max": 2.0, "scale": 0.05})

    # ================= 6. ride height while running: <= 45 cm, less bounce =================
    R["ride_cap"] = RewardTermCfg(
        func=p16j.ride_cap16j, weight=_f("XT16J_RIDE_W", -2.0),
        params={"height_sensor_name": "base_clearance", "command_name": "twist_target",
                "h_max": _f("XT16J_RIDE_MAX", 0.45), "scale": 0.02, "v_on": 1.5, "v_full": 2.5})
    R["run_bounce"] = RewardTermCfg(
        func=p16j.run_bounce16j, weight=_f("XT16J_BOUNCE_W", -0.3),
        params={"command_name": "twist_target", "vz_scale": 0.2, "v_on": 1.5, "v_full": 2.5})

    if play:
        return cfg
    # standing before the launch is trained longer (the nose dip happens there)
    tw = cfg.commands["twist"]
    tw.stick_max = top + 0.5
    tw.launch_hold_s = (_f("XT16J_HOLD_LO", 0.8), _f("XT16J_HOLD_HI", 2.0))

    # ================= 5. speed: 6.5 -> 7.0, slowly =================
    sp = cfg.curriculum["speed_levels"]
    p = sp.params
    sp.params = {**p, "x_max_by_terrain": {"*": top},
                 "seed_by_terrain": {**(p.get("seed_by_terrain") or {}), "flat": v0},
                 "floor_by_terrain": {**(p.get("floor_by_terrain") or {}), "flat": v0},
                 "ceiling_by_terrain": {**(p.get("ceiling_by_terrain") or {}), "flat": top},
                 "step_up": _f("XT16J_STEP_UP", 0.1),
                 "cooldown_steps": int(_f("XT16J_COOLDOWN", 1080))}
    return cfg
