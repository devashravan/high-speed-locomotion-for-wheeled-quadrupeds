"""dhav1w ``phase16b`` env: p16_1000 continued with the wheel-speed, leg-use, yaw and posture problems
fixed, stability over speed. See ``docs/phase16b.md`` and ``mdp/phase16b.py``.

Built on the Phase16 env (the one p16_1000 trained in), so the warm start, the terrain names and
the speed grid carry over exactly. Same deploy contract (60 x 24 actor vector, 16 actions, one
TorchScript file with its gait clock and the mirror). Changes:

1. Wheel speed below XTerra's 40 rad/s: a hard 38 rad/s cap on the wheel target inside the policy
   (``rl/phase16b_model.py``), a quadratic cost from 34 rad/s, a CaT from 37 rad/s. Rolling alone
   now tops out at 38 x 0.086 = 3.27 m/s; above that the legs supply the speed.
2. Speed ceiling 5 m/s (deploy lin_vel_x = 5): stability first, speed later.
3. Legs whenever the robot moves: trot reference + contact clock gated on the motion command
   (forward speed OR turn rate) from 0.5 m/s, with a short hybrid stride (8 cm, 4 cm lift) below
   the wheels' share; the gait-shaping penalties relax there instead of above 3 m/s.
4. Yaw gait: a 15 % turning lane (0-2.5 m/s, 0.5-1.5 rad/s, 30 % on the spot) stepped by the trot
   clock, turn shake priced, yaw target capped at 4 m/s^2 / |vx|, deploy ang_vel_z +-1.5.
5. Posture: nose-down priced at every speed (level to 4 deg nose-up free) + nose-down CaT from
   3 deg; hip ab/adduction priced linearly beyond 2 deg; the hip CaT tightened from 17 to 7 deg.
6. Terrain mix: from Phase16's sprint mix to its full mix over the first 600 iterations.
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase16b as p16b

from .phase10_env_cfg import SENSOR, WHEELS

HIPS = tuple(f"{leg}_hip_joint" for leg in ("FL", "FR", "RL", "RR"))
from .phase16_env_cfg import SEED_16, X_MAX_16, dhav1w_phase16_env_cfg


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


VX_MAX_16B = 5.0                                   # m/s, speed ceiling (deploy lin_vel_x)
WZ_MAX_16B = 1.5                                   # rad/s (deploy ang_vel_z)
WHEEL_CAP_16B = 38.0                               # rad/s, hard cap on the wheel target (XTerra: 40)
WHEEL_SCALE = 5.0                                  # wheel action scale (deploy.yaml)
# gait-shaping penalties Phase5/6 relaxed above 3 m/s of forward command: (relax, v_full)
RELAX_16B = {"lin_vel_z": (0.6, 1.0), "action_rate": (0.4, 1.0), "smoothness": (0.4, 1.0),
             "soft_landing": (0.6, 1.0), "joint_pos_penalty": (0.85, 3.0),
             "ground_reaction_force_moving": (0.6, 1.0), "wheel_air_dwell": (1.0, 1.0),
             "wheel_contact_cycles": (1.0, 1.0), "stance_symmetry": (1.0, 1.0)}


def x_max_16b(top: float = VX_MAX_16B) -> dict:
    return {k: min(float(v), top if k in ("flat", "random_rough") else top - 0.5) for k, v in X_MAX_16.items()}


def dhav1w_phase16b_env_cfg(play: bool = False, stage: int | None = None,
                            history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase16_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards
    tgt = "twist_target"
    wheels = SceneEntityCfg("robot", joint_names=WHEELS, preserve_order=True)
    v_on, v_full, yaw_k = _f("XT16B_GAIT_V0", 0.5), _f("XT16B_GAIT_V1", 1.0), _f("XT16B_YAW_K", 1.0)
    vx_max, wz_max = _f("XT16B_VX_MAX", VX_MAX_16B), _f("XT16B_WZ_MAX", WZ_MAX_16B)

    # ---- command: turning lane, yaw target cap, deploy ranges ----
    tw = p16b.upgrade_to_phase16b_command(
        cfg, rel_turn_envs=_f("XT16B_TURN", 0.15), turn_vx_max=_f("XT16B_TURN_VX", 2.5),
        turn_in_place=_f("XT16B_TURN_SPOT", 0.3), turn_wz_range=(_f("XT16B_TURN_WZ0", 0.5), wz_max),
        yaw_lat_acc=_f("XT16B_YAW_ACC", 4.0))
    tw.ranges.ang_vel_z = (-wz_max, wz_max)
    if not play:
        tw.stick_max = vx_max + 0.5

    # ================= 1. wheel speed =================
    R["wheel_overspeed"] = RewardTermCfg(
        func=p16b.wheel_over16b, weight=_f("XT16B_WHEEL_W", -2.0),
        params={"wheel_cfg": wheels, "soft": _f("XT16B_WHEEL_SOFT", 34.0), "scale": 4.0})

    # ================= 3. legs whenever the robot moves =================
    for name, (relax, vf) in RELAX_16B.items():
        t = R.get(name)
        if t is None or "inner" not in (t.params or {}):
            continue
        R[name] = RewardTermCfg(
            func=p16b.motion_relaxed, weight=t.weight,
            params={"inner": t.params["inner"], "inner_params": dict(t.params.get("inner_params") or {}),
                    "command_name": tgt, "v_on": v_on, "v_full": max(vf, v_full), "relax": relax, "yaw_k": yaw_k})
    R["gait_imitation"] = RewardTermCfg(
        func=p16b.gait_imitation16b, weight=_f("XT16B_IMIT_W", 1.5),
        params={"ref_command": "twist_ref", "clock_command": "twist", "motion_command": tgt, "v_on": v_on,
                "v_full": v_full, "yaw_k": yaw_k, "stride_min": _f("XT16B_STRIDE", 0.08),
                "lift_min": _f("XT16B_LIFT", 0.04), "v_step": 1.0})
    R["gait_clock_contact"] = RewardTermCfg(
        func=p16b.gait_clock_contact16b, weight=_f("XT16B_CLOCK_W", 1.0),
        params={"clock_command": "twist", "motion_command": tgt, "sensor_name": SENSOR,
                "v_on": v_on, "v_full": v_full, "yaw_k": yaw_k})
    if "wheel_air_time" in R:
        R["wheel_air_time"].params = {**R["wheel_air_time"].params, "v0": 0.8, "v1": 1.3}
    # the legs push from below the new rolling limit (3.27 m/s)
    for k in ("stance_stroke", "swing_protraction", "touchdown_reach"):
        if k in R and "v0" in (R[k].params or {}):
            R[k].params = {**R[k].params, "v0": 2.8, "v1": 3.3}

    # ================= 4. yaw gait =================
    R["turn_shake"] = RewardTermCfg(func=p16b.turn_shake16b, weight=_f("XT16B_SHAKE_W", -0.2),
                                    params={"command_name": tgt})
    if "track_ang_vel_z" in R:
        R["track_ang_vel_z"].weight *= _f("XT16B_YAW_TRACK", 1.5)

    # ================= 5. posture =================
    R["pitch_band"] = RewardTermCfg(func=p16b.pitch_band16b, weight=_f("XT16B_PITCH_W", -15.0),
                                    params={"down_free_deg": 0.5, "up_free_deg": 4.0})
    R["hip_abs"] = RewardTermCfg(func=p16b.hip_abs16b, weight=_f("XT16B_HIP_W", -5.0),
                                 params={"free": 0.035, "asset_cfg": SceneEntityCfg("robot", joint_names=HIPS)})
    cat = R.get("cat_constraints")
    if cat is not None:
        cat.params = {**cat.params, "hip_free": _f("XT16B_HIP_CAT", 0.12)}
    # CaT terms merge (max) into env._xt_cat_delta, so they come after cat_constraints
    R["nose_cat"] = RewardTermCfg(func=p16b.nose_cat16b, weight=-1.0,
                                  params={"free_deg": _f("XT16B_NOSE_CAT", 3.0), "scale_deg": 6.0, "p_max": 0.05})
    R["wheel_cat"] = RewardTermCfg(func=p16b.wheel_cat16b, weight=-1.0,
                                   params={"wheel_cfg": wheels, "hard": _f("XT16B_WHEEL_HARD", 37.0), "span": 3.0, "p_max": 0.05})

    if play:
        return cfg

    # ================= 2. speed ceiling, 6. terrain mix =================
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "x_max_by_terrain": x_max_16b(vx_max),
                    "seed_by_terrain": {k: min(float(v), vx_max - 0.5) for k, v in SEED_16.items()}}
    ts = cfg.curriculum.get("terrain_sampler")
    if ts is not None:
        ts.params = {**ts.params, "sprint_until": _f("XT16B_SPRINT_IT", 0), "blend_until": _f("XT16B_BLEND_IT", 600)}
    return cfg
