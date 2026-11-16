"""dhav1w ``highspeed_stride_robust`` env: the stability line made safe and robust
inside the problem statement's envelope.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStrideRobust-Dhav1w-Phase3``, for
``--warm_start`` from ``highspeed_stride_stability2`` ``model_2500``. Same
network, observations and actions; deploy contract unchanged. Builds on
:func:`.highspeed_stride_stability3_env_cfg.dhav1w_highspeed_stride_stability3_env_cfg`.
The functions are in ``mdp/robust.py``; the loss is in ``rl/clearance_ppo.py``.

Why. stability2 ``model_2500`` finishes the mixed course 11/12 (seeds 0-2,
2.5-4.0 m/s) and runs 100 m in 21.3 s, but (a) it was never trained against a
self-contact as a failure, (b) its payload box is +-3.7 cm of robot COM, not the
PS's +-7 cm, (c) its pushes are at the COM and halved at speed, (d) its wheel
friction is drawn once per run, (e) it trained on a simplified wheel contact
(condim 3) that the evaluator does not use, and (f) its curricula hold 25-35 %
falls on the obstacle columns.

R1. Terrain inside the PS envelope ("flat + uneven terrain, up to ~10 cm
    obstacles"; team decision, rith-run doc 40.1): no stairs, no slope columns,
    curb rings / blocks 2-12 cm. Mix: flat 0.40, random rough 0.20, heightfield
    obstacles 0.10 (2-10 cm), curb rings 0.20, blocks 0.10.
R2. Evaluator wheel contact: wheels condim 6, friction 0.8 / 0.02 / 0.01, solimp
    width 0.001; body geoms condim 3 (the values of ``xmls/dhav1w.xml``, which
    sim2sim and xTerra's evaluator load; same as rith-run's ``EVAL_COLLISION``).
    rith-run measured the condim-3 gap at ~1.1 m/s of top speed. Plus per-episode
    grass-like rolling resistance 0.005-0.02 m and contact softness. The fleet
    speed cap therefore starts at 5.0 m/s (model_2500's evaluator speed), not 6.0.
R3. Self-contact is a failure: ``self_contact`` termination (> 1 N, every physics
    substep; probability ramped 0.2 -> 1 over 300 iterations) and
    ``failure_penalty`` -100 on every non-time-out termination.
R4. Thigh-driven stroke above the rolling limit: ``thigh_stroke_share`` +0.5,
    ``calf_speed_over_reserve`` -1.0 (both x the 3.2 -> 4.2 m/s speed gate).
R5. PS disturbances, on a robust lane (60 % of the envs) scaled by one severity:
    payload COM box +-7 / +-7 / -3..+14 cm of TRUNK -> +-13.3 / +-13.3 /
    -3..+26.6 cm (= +-7 / +-7 / +14 cm of ROBOT COM at 10 kg); pushes lateral
    with probability 0.7, at a point up to +-0.20 m along the trunk and -5..+15 cm
    in height, full size at any speed.
R6. Wheel friction re-drawn per wheel every 2-6 s within the episode (0.25-1.5).
R7. Curricula gated on falls, speed and terrain decoupled: terrain rows promote
    only while the column's fall share is <= 15 %; each non-flat column has its
    own speed cap that rises while its fall share is <= 10 % and falls above 25 %;
    the robust severity rises while the robust lane falls <= 5 points more than
    the nominal lane.
R8. README stance at zero command: ``stand_still`` -0.5 -> -1.5.
    ``scripts/readme_check_dhav1w.py`` on model_2500 measured 0.113 rad off
    ``default_joint_pos`` at RL thigh after 5 s at a zero command (base height
    and tilt inside the limits). ``stand_still`` is already the README's
    "posture penalty gated on near-zero command".
"""

import copy
import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg, TerminationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.spec_config import CollisionCfg

from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import robust as rb

from .env_cfgs import LEG_ORDER
from .highspeed_stride_stability3_env_cfg import dhav1w_highspeed_stride_stability3_env_cfg

_WHEEL_REGEX = "^[FR][LR]_wheel_collision$"
_WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER)

# R2: the contact xmls/dhav1w.xml declares (rith-run EVAL_COLLISION).
EVAL_WHEEL_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={_WHEEL_REGEX: 6, ".*_collision": 3},
    priority={_WHEEL_REGEX: 1},
    friction={_WHEEL_REGEX: (0.8, 0.02, 0.01)},
    solimp={_WHEEL_REGEX: (0.9, 0.95, 0.001)},
    contype=1,
    conaffinity=1,
)

_TERRAIN_PROPORTIONS = {          # R1 (10 columns: 4 / 2 / 1 / 2 / 1)
    "flat": 0.40,
    "random_rough": 0.20,
    "obstacles": 0.10,
    "curb_rings": 0.20,
    "blocks": 0.10,
}
_OBSTACLE_HEIGHT = (0.02, 0.12)   # R1 [m]
_X_START = 5.0                    # R2 [m/s]
_SELF_CONTACT_FORCE = 1.0         # R3 [N]
_SELF_CONTACT_P0 = 0.2            # R3
_SELF_CONTACT_RAMP = 7200         # R3 env steps (300 iterations)
_FAILURE_WEIGHT = -100.0          # R3 (x step_dt 0.02 = -2.0 per failure)
_THIGH_SHARE_WEIGHT = 0.5         # R4
_CALF_RESERVE_WEIGHT = -1.0       # R4
_ROBUST_FRAC = 0.6                # R5
_T_XY_END = (-0.133, 0.133)       # R5 [m] trunk shift = +-7 cm robot COM at 10 kg
_T_Z_END = (-0.03, 0.266)         # R5 [m] trunk shift = +14 cm robot COM at 10 kg
_PATCH_INTERVAL_S = (2.0, 6.0)    # R6
_PATCH_FRICTION = (0.25, 1.5)     # R6
_FALL_UP_TERRAIN = 0.15           # R7
_STAND_STILL_WEIGHT = -1.5        # R8
# R7: column -> (cap start, cap max [m/s], terrain level needed to raise)
_COLUMN_CAPS = {
    "random_rough": (4.5, 6.0, 8.0),
    "obstacles": (4.5, 6.0, 8.0),
    "curb_rings": (3.0, 4.5, 12.0),   # row 12 of 20 = ~8.3 cm, the wheel radius
    "blocks": (3.0, 4.5, 12.0),
}


def dhav1w_highspeed_stride_robust_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``highspeed_stride_stability3`` inside the PS envelope, with failure
    terminations, PS disturbances and fall-gated curricula."""
    cfg = dhav1w_highspeed_stride_stability3_env_cfg(play=play)
    R = cfg.rewards

    # ================= R1: terrain inside the PS envelope =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        subs = {name: gen.sub_terrains[name] for name in _TERRAIN_PROPORTIONS}
        for name, p in _TERRAIN_PROPORTIONS.items():
            subs[name].proportion = p
        for name in ("curb_rings", "blocks"):
            subs[name].height_range = _OBSTACLE_HEIGHT
        assert abs(sum(s.proportion for s in subs.values()) - 1.0) < 1e-9
        gen.sub_terrains = subs
    twist = cfg.commands["twist"]
    twist.terrain_speed_caps = {k: v for k, v in twist.terrain_speed_caps.items() if k in _TERRAIN_PROPORTIONS}
    twist.terrain_yaw_caps = {k: v for k, v in twist.terrain_yaw_caps.items() if k in _TERRAIN_PROPORTIONS}

    # ================= R2: evaluator wheel contact =================
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, collisions=(EVAL_WHEEL_COLLISION,))

    # ================= R3: self-contact is a failure =================
    sensors = list(cfg.scene.sensors)
    i = [s.name for s in sensors].index("self_contact")
    sensors[i] = dataclasses.replace(sensors[i], history_length=cfg.decimation)
    cfg.scene.sensors = tuple(sensors)
    cfg.terminations["self_contact"] = TerminationTermCfg(
        func=rb.self_contact_ramped,
        params={"sensor_name": "self_contact", "force_threshold": _SELF_CONTACT_FORCE,
                "p_start": _SELF_CONTACT_P0, "ramp_steps": _SELF_CONTACT_RAMP},
    )
    R["failure_penalty"] = RewardTermCfg(func=gpr.is_terminated, weight=_FAILURE_WEIGHT)

    # ================= R4: thigh-driven stroke above the rolling limit =================
    legs = copy.deepcopy(R["stance_leg_power"].params["asset_cfg"])
    gate = {k: R["stance_leg_power"].params[k] for k in ("v0", "v1")}
    R["thigh_stroke_share"] = RewardTermCfg(
        func=rb.thigh_stroke_share, weight=_THIGH_SHARE_WEIGHT,
        params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                "asset_cfg": legs, **gate},
    )
    R["calf_speed_over_reserve"] = RewardTermCfg(
        func=rb.calf_speed_over_reserve, weight=_CALF_RESERVE_WEIGHT,
        params={"command_name": "twist", "asset_cfg": copy.deepcopy(legs), **gate},
    )

    # ================= R8: README stance at zero command =================
    R["stand_still"].weight = _STAND_STILL_WEIGHT

    cfg.metrics = dict(cfg.metrics)
    cfg.metrics["self_contact"] = MetricsTermCfg(
        func=rb.self_contact_any, params={"force_threshold": _SELF_CONTACT_FORCE})

    if play:
        return cfg

    # ================= R2: grass-like rolling resistance and softness =================
    wheels = SceneEntityCfg("robot", geom_names=_WHEEL_GEOMS)
    cfg.events["wheel_rolling_softness"] = EventTermCfg(
        func=rb.wheel_rolling_softness, mode="reset", params={"asset_cfg": wheels})

    # ================= R5: PS payload box and push, robust lane =================
    inertia = cfg.events["base_inertia"]
    p = inertia.params
    cfg.events["base_inertia"] = EventTermCfg(
        func=rb.payload_com_lanes, mode="reset",
        params={
            "asset_cfg": p["asset_cfg"], "alpha_range": p["alpha_range"],
            "t1_range": p["t1_range"], "t2_range": p["t2_range"], "t3_range": p["t3_range"],
            "t1_range_end": _T_XY_END, "t2_range_end": _T_XY_END, "t3_range_end": _T_Z_END,
            "zero_frac": p["zero_frac"], "robust_frac": _ROBUST_FRAC,
        },
    )
    push = cfg.events["push_force"]
    cfg.events["push_force"] = EventTermCfg(
        func=rb.lateral_point_push, mode="step",
        params={
            "asset_cfg": push.params["asset_cfg"],
            "force_magnitude": push.params["force_magnitude"],
            "duration_s": push.params["duration_s"], "cooldown_s": push.params["cooldown_s"],
            "command_name": "twist", "push_relax": push.params["push_relax"],
            "v0": push.params["v0"], "v1": push.params["v1"], "robust_frac": _ROBUST_FRAC,
        },
    )

    # The yaw-moment event rewrites the base torque every step; this one keeps the push's lever torque.
    yaw = cfg.events["yaw_moment"]
    cfg.events["yaw_moment"] = EventTermCfg(func=rb.yaw_moment_with_push, mode="step", params=dict(yaw.params))

    # ================= R6: wheel friction patches within the episode =================
    cfg.events["friction_patches"] = EventTermCfg(
        func=dr.geom_friction, mode="interval", interval_range_s=_PATCH_INTERVAL_S,
        params={"asset_cfg": copy.deepcopy(wheels), "ranges": _PATCH_FRICTION,
                "operation": "abs", "shared_random": False},
    )

    # ================= R7: fall-gated curricula =================
    twist.terrain_speed_caps = {**twist.terrain_speed_caps, **{k: v[0] for k, v in _COLUMN_CAPS.items()}}
    terr = cfg.curriculum["terrain_levels"]
    cfg.curriculum = dict(cfg.curriculum)
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
        func=rb.terrain_levels_fall_gated,
        params={
            **{k: v for k, v in terr.params.items() if k != "promote_ratio_by_terrain"},
            "promote_ratio_by_terrain": {k: v for k, v in terr.params["promote_ratio_by_terrain"].items()
                                         if k in _TERRAIN_PROPORTIONS},
            "max_fall_up": _FALL_UP_TERRAIN,
        },
    )
    cfg.curriculum["obstacle_speed"] = CurriculumTermCfg(
        func=rb.column_speed_caps_gated,
        params={"command_name": "twist", "columns": dict(_COLUMN_CAPS)},
    )
    cfg.curriculum["robust_severity"] = CurriculumTermCfg(
        func=rb.robust_severity, params={"robust_frac": _ROBUST_FRAC})
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "x_start": _X_START}

    return cfg
