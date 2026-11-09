"""dhav1w ``phase3`` env: Phase2 + steps, energy, turning and sideways fixes.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3``. Builds on
:func:`.phase2_env_cfg.dhav1w_phase2_env_cfg`, so Phase2 (and the
``runs/p2_run5/model_3500`` it produced) stays reproducible. Observation and
action widths are unchanged, so every stage resumes from the previous one.

Stages are CUMULATIVE and chosen with the env var ``XT_STAGE`` (1-8, default 8),
read when the task is registered (i.e. at import):

1. Cheap fixes + match the PS envelope + energy:
   - directional_progress pays at most 1.05 * |cmd_xy| (no overshoot bonus).
   - energy_cot = sum_16 max(0, tau*qdot) / (m g max(|v_cmd|, 0.5)), weight -0.05
     (-0.1 at stage 5).
   - wheel_slip (sideways scrub only), joint_torque_rate_l2,
     joint_pos_limits (parity rewards).
   - yaw tracking std back to clip(0.4|cmd|, 0.1, 0.5) (tight near zero).
   - axis-only lane down to 10% of the axis cap (slow turns / sidesteps).
   - velocity-kick pushes up to +-0.8 m/s in x/y (stage 2 replaces them with
     the PS force push); payload COM +-0.07 m x/y and
     -0.03..+0.14 m z (PS envelope).
   - speed gate: raising also needs a mean absolute at-cap error < 0.35 m/s,
     and the cap is lowered while that error is > 0.50 m/s.
2. Stairs, PS push, energy bonus (resume from runs/p3_s1d/model_4299):
   - 6th terrain column "stairs": repeated short staircases over the whole
     tile (terrains/stair_hills.py), 1 step x 1 cm at level 0 -> 4 steps x
     11 cm at level 19, box risers; 20% of envs; commands there capped at
     ||cmd_xy|| <= 1.5 m/s so the terrain promotion is reachable.
   - energy: the linear CoT penalty is replaced by a bounded, tracking-gated
     bonus  K_track * exp(-CoT/0.4),  CoT from sum_16 |tau*qdot|  (+0.5).
   - stepping: lift_limb_on_face trigger widened (stalled below 70% of the
     command, was 30%), body_lift_when_stalled (+0.25), wheel_stumble (-0.5),
     thigh/calf load on terrain (-1.0), self-collisions (-1.0).
   - push: the velocity kick is replaced by the PS push as a force: 150-250 N
     in a random horizontal direction for 0.1 s, every 5-10 s.
   - runner cfg: entropy 0.005 -> 0.003, action std cap 0.6 -> 0.5.
   - payload drawn once per episode (was re-drawn every 4-6 s mid-run).
3. Stair stepping (resume from model_5800). A per-wheel RISER FLAG (horizontal-
   dominant wheel force; held 0.5 s or until the wheel lands higher; one wheel
   per pair eligible at a time, larger face force first) gates everything:
   - riser_lift (+1): an eligible wheel's swing (<= 0.4 s) and upward speed;
     replaces lift_limb_on_face. riser_push (-1): a wheel pressing on a riser
     > 0.3 s without lifting; replaces wheel_stumble. pair_double_lift (-1):
     both wheels of a pair airborne (the hop). terrain_rise (+3 per 10 cm the
     ground under the base rises; hop-proof). heading_hold (-0.5 per rad of
     heading error, clipped at 0.5 rad, straight commands only |wz| <= 0.35):
     turning away from a riser is charged for as long as the heading is
     wrong. body_lift removed.
   - while flagged: wheel_air_dwell ramp 0.04 -> 0.30 s and x0.2,
     joint_pos_penalty x0.4, wheel_contact_cycles x0.2.
   - stairs: risers 0.05 -> 0.12 m (the <= 6 cm levels were rollable and taught
     pushing), treads 0.40 m at level 0 -> 0.20 m at the top (+-10 %); stairs
     column promoted at 50 % of the
     commanded displacement, commands there capped at 1.0 m/s and 0.3 rad/s.
4. Yaw (resume from model_7299, which climbs the stairs but turns left at
   +0.09 rad/s on a straight 3 m/s command in MuJoCo from a lopsided rear
   stance):
   - mirror-symmetric actor (rl_cfg: actor.mirror) removes any built-in turn
     by construction (post-hoc on model_7299: 14.6 m -> 0.4 m drift over 31 m).
   - constant_yaw_moment: per episode tau_z ~ U(-1.5, 1.5) N m on the base
     (0 in 30 % of envs) so the policy learns to null REAL asymmetry (payload
     COM up to 7 cm off-centre, motor spread). The first Stage 4 run used
     +-4 N m plus a stance_symmetry penalty: the drift swung between
     checkpoints (+14 m .. -20 m) and 10 kg stair climbing was lost.
5. Sprint (resume from the mirrored model_7800; leaderboard: ours 3.7 m/s,
   1st 5.15, xTerra's baseline 5.54). The wheels roll out at 3.44 m/s and a
   grounded wheel above 45 rad/s is FORCED to brake (mjlab's dc_motor_clip
   torque ceiling goes negative past the no-load speed, and the velocity
   target is clipped at 45), while a rolling wheel can only push with tau/R.
   So past ~3.9 m/s the legs have to propel: a stance leg sweeps its axle
   backward (the wheel rolls slower than the body, freeing torque), then
   lifts for the forward swing.
   The first run (x_max 6 on the speed exam) never got a command above 4.2:
   the exam needs |v - cap| < 0.35 at the cap, impossible by rolling.
   - sprint lane: 70 % of the eligible flat/rough envs (~19 % of all) commanded 3.5-6 m/s straight
     ahead, whatever the cap; never certify. Exam ceiling stays 4.0.
   - terrain mix: flat 0.30, rough 0.20 (capped 4.5 m/s), slopes 0.05 + 0.05,
     obstacles 0.20, stairs 0.20.
   - speed gate g = clip((|vx_cmd| - 3.2) / 1.0, 0, 1) relaxes what charged a
     stride: joint_pos_penalty x0.1, wheel_air_dwell and wheel_contact_cycles
     off, lin_vel_z x0.1, ang_vel_xy x0.2, flat_orientation / base_height /
     action_rate / smoothness x0.5, energy bonus off (all at g = 1).
   - sprint_speed (+1 per m/s above 3.0, sprint commands only),
     stance_retraction (+0.5 x g, body outruns the stance axles),
     wheel_air_time (+0.3 x g, swing), bound_gait (+0.25 x g),
     wheel_overspeed (-0.005 per rad/s over 44).
   Stairs (still capped at 1.0 m/s), pushes, payload, yaw moment and the
   70 deg fall stay as they are.
6. Sideways: diagonal-trot guidance under lateral commands; touchdown and
   landing penalties relaxed under lateral commands.
7. Nominal wheel speeds inside the actor (skid-steer feed-forward, ramped in).
   Not for use with the speed stage: a running stance holds the wheel.
8. Hardware polish (runner cfg): entropy 0.001, std cap 0.4; energy bonus +0.75.
"""

import copy
import dataclasses
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from xterra_loco.mjlab.rl.teacher import TEACHER_TERMS
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.terrains import BoxBarsTerrainCfg, BoxStairHillsTerrainCfg

from .env_cfgs import AXLE_SITES, LEG_JOINT_NAMES
from .phase2_env_cfg import dhav1w_phase2_env_cfg


def phase3_stage() -> int:
    """The active stage, from ``XT_STAGE`` (default 8 = everything)."""
    return max(1, min(8, int(os.environ.get("XT_STAGE", "8"))))


_STEP_HEIGHT = (0.01, 0.11)   # m riser, terrain level 0 -> top
_STAIR_MAX_STEPS = 4          # risers per staircase at the top level (1 at level 0)
_STAIRS_SPEED_CAP = 1.5       # m/s, max ||cmd_xy|| on the stairs column (stage 2)
_STEP_HEIGHT_S3 = (0.05, 0.12)  # stage 3: skip the rollable levels
_TREAD_S3 = (0.20, 0.40)
_STAIRS_SPEED_CAP_S3 = 1.0
_STAIRS_YAW_CAP_S3 = 0.3
_ROBOT_MASS_KG = 22.9
_LEGS = ("FL", "FR", "RL", "RR")
_X_SPRINT = 6.0               # stage 5: top of the sprint lane / progress cap
_SPRINT_RANGE = (3.5, 6.0)    # stage 5: sprint-lane command range [m/s]
_SPRINT_TERRAINS = ("flat", "random_rough")
_SPEED_V0 = 3.2     # stage 5: speed gate 0 at this commanded |vx| ...
_SPEED_V1 = 4.2     # ... and 1 from here on (the wheels roll out at 3.44)


def _speed_relax(R: dict, name: str, relax: float) -> None:
    """Wrap ``R[name]`` in :func:`xr.speed_relaxed` so it fades by ``relax`` with
    the commanded speed (gate ``_SPEED_V0 -> _SPEED_V1``). Params stay at the top
    level (the manager resolves SceneEntityCfg values there)."""
    t = R[name]
    assert "_inner" not in t.params, f"{name} is already speed-relaxed"
    t.params = {
        "_inner": f"{t.func.__module__}.{t.func.__qualname__}",
        "_cmd": "twist", "_v0": _SPEED_V0, "_v1": _SPEED_V1, "_relax": relax,
        **t.params,
    }
    t.func = xr.speed_relaxed



def dhav1w_phase3_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    stage = phase3_stage() if stage is None else stage
    cfg = dhav1w_phase2_env_cfg(play=play)
    R = cfg.rewards
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES)

    # ================= stage 1 =================
    R["directional_progress"].params = {
        **R["directional_progress"].params, "cmd_cap_factor": 1.05,
    }
    R["energy_cot"] = RewardTermCfg(
        func=xr.mechanical_cot,
        # -0.1 in the first stage-1 run; halved with the slip change below
        # (energy + full slip together removed the leg-assisted gait).
        weight=-0.1 if stage >= 8 else -0.05,
        params={"command_name": "twist", "mass_kg": _ROBOT_MASS_KG, "min_speed": 0.5},
    )
    # Sideways wheel scrub only. (gpr.feet_slide summed the axle speed, i.e.
    # penalised driving fast; the full slip version also charged the leg-push
    # gait that gives speed above the wheels' rolling limit.)
    R["wheel_slip"] = RewardTermCfg(
        func=xr.wheel_slip, weight=-0.05,
        params={
            "sensor_name": "wheels_ground_contact",
            "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
            "wheel_cfg": SceneEntityCfg(
                "robot",
                joint_names=tuple(f"{leg}_wheel_joint" for leg in ("FL", "FR", "RL", "RR")),
                preserve_order=True,
            ),
            "lateral_only": True,
        },
    )
    R["joint_torque_rate"] = RewardTermCfg(
        func=gpr.joint_torque_rate_l2, weight=-5.0e-8, params={},
    )
    R["joint_pos_limits"] = RewardTermCfg(
        func=gpr.joint_pos_limits, weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    R["track_ang_vel_z"].params = {
        **R["track_ang_vel_z"].params, "std_min": 0.1, "std_max": 0.5,
    }

    if not play:
        twist = cfg.commands["twist"]
        twist.axis_only_min_frac = 0.1
        push = cfg.events["push_robot"]
        push.params["velocity_range"] = {
            **push.params["velocity_range"],
            "x": (-0.8, 0.8),
            "y": (-0.8, 0.8),
        }
        inertia = cfg.events.get("base_inertia")
        if inertia is not None:
            inertia.params = {
                **inertia.params,
                "t1_range": (-0.07, 0.07),
                "t2_range": (-0.07, 0.07),
                "t3_range": (-0.03, 0.14),
            }
        cfg.curriculum["speed_levels"].params = {
            **cfg.curriculum["speed_levels"].params,
            "max_abs_err_up": 0.35,
            "max_abs_err_down": 0.50,
        }

    # ================= stage 2: stairs, PS push, energy bonus =================
    if stage >= 2:
        gen = cfg.scene.terrain.terrain_generator
        subs = dict(gen.sub_terrains)
        subs["random_rough"].proportion = 0.20
        subs["hf_pyramid_slope"].proportion = 0.10
        subs["hf_pyramid_slope_inv"].proportion = 0.10
        # Appended LAST so the existing column ids keep their meaning.
        subs["stairs"] = BoxStairHillsTerrainCfg(
            proportion=0.20,
            step_height_range=_STEP_HEIGHT,
            max_steps=_STAIR_MAX_STEPS,
        )
        gen.sub_terrains = subs
        if not play:
            cfg.commands["twist"].terrain_speed_caps = {"stairs": _STAIRS_SPEED_CAP}

        # ---- energy: bounded, tracking-gated bonus instead of the penalty ----
        R.pop("energy_cot", None)
        R["energy_eff"] = RewardTermCfg(
            func=xr.cot_efficiency,
            weight=0.75 if stage >= 8 else 0.5,
            params={"command_name": "twist", "mass_kg": _ROBOT_MASS_KG,
                    "min_speed": 0.5, "cot_scale": 0.4},
        )

        # ---- stepping ----
        R["lift_limb_on_face"] = RewardTermCfg(
            func=gpr.lift_limb_on_face_contact, weight=0.5,
            params={
                "sensor_name": "wheels_ground_contact",
                "asset_cfg": axles,
                "command_name": "twist",
                "projected_velocity_frac": 0.7,
                "projected_velocity_max": 1.5,
            },
        )
        R["body_lift_when_stalled"] = RewardTermCfg(
            func=gpr.body_lift_when_stalled, weight=0.25,
            params={"command_name": "twist"},
        )
        R["wheel_stumble"] = RewardTermCfg(
            func=xr.wheel_stumble, weight=-0.5,
            params={"sensor_name": "wheels_ground_contact"},
        )
        R["wheel_air_dwell"].params = {
            **R["wheel_air_dwell"].params,
            "command_name": "twist",
            "stall_relax": 0.8,
            "stall_relax_hold": 0.5,
        }

        # ---- self-collisions ON in training ----
        # The robot entity's CollisionCfg sets conaffinity 0 (robot geoms only
        # collide with the terrain), so in training the legs passed through
        # each other freely, while the MJCF that sim2sim and xTerra's
        # evaluator load collides every leg geom with every other. Matching
        # the evaluator also lets the self-contact sensor below see anything.
        # Copies, not in-place edits: the entity cfg is shared with Phase1/2.
        robot = cfg.scene.entities["robot"]
        cfg.scene.entities["robot"] = dataclasses.replace(
            robot,
            collisions=tuple(dataclasses.replace(c, conaffinity=1) for c in robot.collisions),
        )

        # ---- contacts that must not happen (reward-only sensors) ----
        cfg.scene.sensors = (cfg.scene.sensors or ()) + (
            ContactSensorCfg(
                name="leg_terrain_contact",
                primary=ContactMatch(
                    mode="geom", entity="robot",
                    pattern=r"(FL|FR|RL|RR)_(hip|thigh|calf)_collision\d*",
                ),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found", "force"),
                reduce="netforce",
                num_slots=1,
                history_length=4,
            ),
            ContactSensorCfg(
                name="self_contact",
                primary=ContactMatch(
                    mode="subtree", entity="robot",
                    pattern=tuple(f"{leg}_hip_link" for leg in _LEGS),
                ),
                secondary=ContactMatch(mode="subtree", entity="robot", pattern="base"),
                fields=("found", "force"),
                reduce="netforce",
                num_slots=1,
            ),
        )
        R["leg_terrain_contact"] = RewardTermCfg(
            func=gpr.undesired_load_bearing_contacts, weight=-1.0,
            params={"sensor_name": "leg_terrain_contact", "threshold": 5.0,
                    "horizontal_ratio": 1.0, "any_direction_threshold": 100.0},
        )
        R["self_collision"] = RewardTermCfg(
            func=xr.contact_count, weight=-1.0,
            params={"sensor_name": "self_contact"},
        )

        if not play:
            # ---- the PS push as a force (mass-dependent), not a velocity kick ----
            cfg.events.pop("push_robot", None)
            cfg.events["push_force"] = EventTermCfg(
                func=xdr.horizontal_push_impulse,
                mode="step",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                    # 150-300 N in the first Stage 2 run; the top 50 N buy
                    # robustness the PS does not test and cost top speed.
                    "force_magnitude": (150.0, 250.0),
                    "duration_s": (0.1, 0.1),
                    "cooldown_s": (5.0, 10.0),
                },
            )
            # ---- payload: one draw per episode, as on the robot ----
            inertia = cfg.events.get("base_inertia")
            if inertia is not None:
                inertia.mode = "reset"
                inertia.interval_range_s = None
                inertia.params = {**inertia.params, "fixed_zero": False}

    # ================= stage 3: stair stepping =================
    if stage >= 3:
        stairs = cfg.scene.terrain.terrain_generator.sub_terrains["stairs"]
        stairs.step_height_range = _STEP_HEIGHT_S3
        stairs.tread_range = _TREAD_S3
        if not play:
            cfg.commands["twist"].terrain_speed_caps = {"stairs": _STAIRS_SPEED_CAP_S3}
            cfg.commands["twist"].terrain_yaw_caps = {"stairs": _STAIRS_YAW_CAP_S3}
            cfg.curriculum["terrain_levels"].params = {
                **cfg.curriculum["terrain_levels"].params,
                "promote_ratio_by_terrain": {"stairs": 0.5},
            }
        for name in ("lift_limb_on_face", "wheel_stumble", "body_lift_when_stalled"):
            R.pop(name, None)
        riser = {"sensor_name": "wheels_ground_contact", "asset_cfg": axles}
        R["riser_lift"] = RewardTermCfg(func=xr.riser_lift, weight=1.0, params=dict(riser))
        R["riser_push"] = RewardTermCfg(func=xr.riser_push, weight=-1.0, params=dict(riser))
        R["pair_double_lift"] = RewardTermCfg(func=xr.pair_double_lift, weight=-1.0, params=dict(riser))
        R["terrain_rise"] = RewardTermCfg(
            func=xr.terrain_rise, weight=3.0,
            params={"height_sensor_name": "base_clearance", "h_ref": 0.10},
        )
        R["heading_hold"] = RewardTermCfg(
            func=xr.heading_hold, weight=-0.5, params={"command_name": "twist"},
        )
        R["wheel_air_dwell"].params = {
            **R["wheel_air_dwell"].params, "riser_relax": 0.8, "riser_ramp": 0.30,
        }
        R["joint_pos_penalty"].params = {**R["joint_pos_penalty"].params, "riser_relax": 0.6}
        R["wheel_contact_cycles"].params = {**R["wheel_contact_cycles"].params, "riser_relax": 0.8}

    # ================= stage 4: yaw robustness =================
    if stage >= 4:
        if not play:
            # After push_force in the dict, so it runs after it each step.
            cfg.events["yaw_moment"] = EventTermCfg(
                func=xdr.constant_yaw_moment,
                mode="step",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                    "torque_range": (-1.5, 1.5),
                    "zero_frac": 0.3,
                },
            )

    # ================= stage 5: sprint (legs past the rolling limit) =================
    # The first Stage 5 run raised the speed-exam ceiling to 6 m/s and relaxed
    # stride penalties above 3.2 m/s. The exam never raised the cap past 4.2:
    # raising needs |v - cap| < 0.35 m/s at the cap, and rolling tops out at
    # ~3.6-3.8, so the policy never saw a 5-6 m/s command and the fastest
    # checkpoint rolled at 3.59 m/s with all four wheels down. This version:
    #   - SPRINT LANE: 70 % of the eligible flat/rough envs are commanded 3.5-6 m/s
    #     straight ahead whatever the cap (never certify); the exam keeps its
    #     4.0 m/s ceiling for everything else.
    #   - speed pays directly: sprint_speed (+1 per m/s above 3.0) on top of
    #     directional_progress (cap 6), and the two halves of a stride get
    #     clock-free shaping: stance_retraction (body outruns the stance
    #     axles) and wheel_air_time (swing).
    #   - the stride penalties fade with the commanded speed as before.
    if stage >= 5:
        for term, std_max in (("track_lin_vel_x", 0.4 * _X_SPRINT),
                              ("track_avg_lin_vel_xy", 0.27 * _X_SPRINT)):
            R[term].params = {**R[term].params, "std_max": std_max}
        R["directional_progress"].params = {
            **R["directional_progress"].params, "max_progress_rate": _X_SPRINT,
        }
        if play:
            cfg.commands["twist"].ranges.lin_vel_x = (-1.0, _X_SPRINT)
        else:
            twist = cfg.commands["twist"]
            twist.rel_sprint_envs = 0.7
            twist.sprint_range = _SPRINT_RANGE
            twist.sprint_terrains = _SPRINT_TERRAINS
            twist.terrain_speed_caps = {**twist.terrain_speed_caps, "random_rough": 4.5}
            # More flat ground to sprint on; the stairs column keeps its share.
            subs = cfg.scene.terrain.terrain_generator.sub_terrains
            subs["flat"].proportion = 0.30
            subs["random_rough"].proportion = 0.20
            subs["hf_pyramid_slope"].proportion = 0.05
            subs["hf_pyramid_slope_inv"].proportion = 0.05
            subs["obstacles"].proportion = 0.20
            subs["stairs"].proportion = 0.20
        # What charged a stride fades with the commanded speed.
        gate = {"speed_v0": _SPEED_V0, "speed_v1": _SPEED_V1}
        R["joint_pos_penalty"].params = {
            **R["joint_pos_penalty"].params, "speed_relax": 0.9, **gate,
        }
        R["wheel_air_dwell"].params = {
            **R["wheel_air_dwell"].params, "command_name": "twist",
            "speed_relax": 1.0, **gate,
        }
        R["wheel_contact_cycles"].params = {
            **R["wheel_contact_cycles"].params, "command_name": "twist",
            "speed_relax": 1.0, **gate,
        }
        for name, relax in (("lin_vel_z", 0.9), ("ang_vel_xy", 0.8),
                            ("flat_orientation", 0.5), ("base_height", 0.5),
                            ("action_rate", 0.5), ("smoothness", 0.5),
                            ("energy_eff", 1.0)):
            _speed_relax(R, name, relax)
        # Speed itself, past the rolling limit.
        R["sprint_speed"] = RewardTermCfg(
            func=xr.sprint_speed, weight=1.0,
            params={"command_name": "twist", "cmd_min": 3.5, "v_floor": 3.0,
                    "v_ceiling": _X_SPRINT},
        )
        # The two halves of a stride, clock-free.
        R["stance_retraction"] = RewardTermCfg(
            func=xr.stance_retraction, weight=0.5,
            params={"sensor_name": "wheels_ground_contact",
                    "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
                    "command_name": "twist", "v0": _SPEED_V0, "v1": _SPEED_V1,
                    "max_rate": 2.0},
        )
        R["wheel_air_time"] = RewardTermCfg(
            func=xr.wheel_air_time, weight=0.3,
            params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                    "v0": _SPEED_V0, "v1": _SPEED_V1, "max_air": 0.25},
        )
        R["bound_gait"] = RewardTermCfg(
            func=xr.bound_gait, weight=0.25,
            params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                    "v0": _SPEED_V0, "v1": _SPEED_V1},
        )
        R["wheel_overspeed"] = RewardTermCfg(
            func=xr.wheel_overspeed, weight=-0.005,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=tuple(f"{leg}_wheel_joint" for leg in _LEGS),
                    preserve_order=True,
                ),
                "limit": 44.0,
            },
        )

    # ================= stage 6: sideways =================
    if stage >= 6:
        R["lateral_trot_sync"] = RewardTermCfg(
            func=xr.lateral_trot_sync, weight=0.5,
            params={"sensor_name": "wheels_ground_contact", "command_name": "twist"},
        )
        R["wheel_contact_cycles"].params = {
            **R["wheel_contact_cycles"].params,
            "command_name": "twist", "lateral_relax_max": 0.9, "vy_ref": 0.3,
        }
        R["soft_landing"].params = {
            **R["soft_landing"].params, "lateral_relax_max": 0.9, "vy_ref": 0.3,
        }

    # Stage 7 lives in the actor (rl_cfg); stage 8 in the PPO cfg and energy weight.
    return cfg


# ================= stage 5d: TG teacher (spec 2026-11-07-tg-teacher-design.md, 3D and 5) =========
# The policy acts through ``GaitTGAction`` (20-d residual on a trajectory generator driven by the
# ``gait_clock`` command). The actor / critic LAYOUTS are the stage-5 ones (360 / 414); only their
# ``actions`` term is re-pointed at the TG term's decoded 16-d action. The privileged ``teacher``
# and ``teacher_critic`` groups are built by ``build_teacher_groups`` from the cfg's own terms, so
# the student env (stock 8 action terms) builds an identical ``teacher`` group from its stock
# ``actions`` term. Widths are pinned by ``xterra_loco.mjlab.rl.teacher.TEACHER_TERMS``.
_TG_ACTION = "tg"
_TG_CLOCK = "gait_clock"
_TG_TERRAINS = {"flat": 0.5, "random_rough": 0.5}
_TG_EPISODE_S = 20.0
_OBS_CLIP = (-100.0, 100.0)


def _tg_clock_obs_terms() -> dict:
    """Fresh ``gait_clock`` (10) and ``tg_state`` (8) one-frame observation terms."""
    from mjlab.managers.observation_manager import ObservationTermCfg
    from mjlab.tasks.velocity import mdp as vmdp

    from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo

    return {
        "gait_clock": ObservationTermCfg(
            func=vmdp.generated_commands, params={"command_name": _TG_CLOCK},
            history_length=0, clip=_OBS_CLIP,
        ),
        "tg_state": ObservationTermCfg(
            func=xo.tg_state, params={"clock_name": _TG_CLOCK, "twist_name": "twist"},
            history_length=0, clip=_OBS_CLIP,
        ),
    }


def build_teacher_groups(cfg: ManagerBasedRlEnvCfg) -> None:
    """Add the ``teacher`` (385) and ``teacher_critic`` (critic + 18) observation groups.

    Every term is COPIED from the cfg's own ``actor`` / ``critic`` groups (``dataclasses.replace``:
    the observation manager writes ``history_length`` into the term cfgs it builds, so the groups
    must not share term objects). In the teacher env the ``actions`` term is already re-pointed at
    the TG term; in the student env it is the stock ``mdp.last_action`` -- both read a 16-d decoded
    action, so the two groups are identical. The cfg needs a ``gait_clock`` command.

    ``teacher``: the seven actor terms x 6 frames (same noise as ``actor``: ``enable_corruption``
    copied), then raw ``base_lin_vel`` (3), ``foot_contact`` (4), ``gait_clock`` (10),
    ``tg_state`` (8), one frame each. ``teacher_critic``: the critic terms (a group-level history
    copied per term), then ``gait_clock`` and ``tg_state``.
    """
    from mjlab.managers.observation_manager import ObservationGroupCfg

    from xterra_loco.mjlab.rl.teacher import ACTOR_HISTORY

    assert _TG_CLOCK in cfg.commands, "build_teacher_groups needs the gait_clock command"
    actor = cfg.observations["actor"]
    critic = cfg.observations["critic"]
    terms = {
        name: dataclasses.replace(t, history_length=ACTOR_HISTORY, clip=_OBS_CLIP)
        for name, t in actor.terms.items()
    }
    terms["base_lin_vel"] = dataclasses.replace(
        critic.terms["base_lin_vel"], history_length=0, clip=_OBS_CLIP, scale=None,
    )
    terms["foot_contact"] = dataclasses.replace(
        critic.terms["foot_contact"], history_length=0, clip=_OBS_CLIP,
    )
    terms.update(_tg_clock_obs_terms())
    assert tuple(terms) == tuple(n for n, _, _ in TEACHER_TERMS), (list(terms), TEACHER_TERMS)
    cfg.observations["teacher"] = ObservationGroupCfg(
        terms=terms,
        concatenate_terms=True,
        enable_corruption=actor.enable_corruption,
        history_length=None,
    )
    hist = critic.history_length
    critic_terms = {
        name: dataclasses.replace(t) if hist is None else dataclasses.replace(t, history_length=hist)
        for name, t in critic.terms.items()
    }
    cfg.observations["teacher_critic"] = dataclasses.replace(
        critic, terms={**critic_terms, **_tg_clock_obs_terms()}, history_length=None,
    )


def _clock_off_gate(R: dict, name: str) -> None:
    """Wrap ``R[name]`` in :func:`xr.clock_off_gated` (acts on the driving row only)."""
    t = R[name]
    assert "_inner" not in t.params, f"{name} is already wrapped"
    t.params = {"_inner": f"{t.func.__module__}.{t.func.__qualname__}", "_clock": _TG_CLOCK, **t.params}
    t.func = xr.clock_off_gated


def _speed_unrelax(R: dict, name: str) -> None:
    """Undo :func:`_speed_relax` on ``R[name]``."""
    t = R[name]
    assert t.func is xr.speed_relaxed, f"{name} is not speed-relaxed"
    p = dict(t.params)
    t.func = xr._resolve_inner(p.pop("_inner"))
    for k in ("_cmd", "_v0", "_v1", "_relax"):
        p.pop(k, None)
    t.params = p


def _tg_teacher_rewards(R: dict) -> None:
    """Spec 5 on top of the stage-5 reward dict (terms not named here are kept verbatim)."""
    R["ground_reaction_force_moving"].params = {
        **R["ground_reaction_force_moving"].params, "reference_force": 250.0,
    }
    # Driving row only: a step at v_on instead of the stage-5 speed relaxation.
    for name in ("wheel_air_dwell", "wheel_contact_cycles", "joint_pos_penalty"):
        R[name].params = {k: v for k, v in R[name].params.items()
                          if k not in ("speed_relax", "speed_v0", "speed_v1")}
    _speed_unrelax(R, "base_height")
    for name in ("wheel_air_dwell", "wheel_contact_cycles", "joint_pos_penalty", "base_height"):
        _clock_off_gate(R, name)
    # lin_vel_z 0.9, ang_vel_xy 0.8, flat_orientation 0.5, energy_eff 1.0 keep their stage-5 relax.
    R["soft_landing"].params = {**R["soft_landing"].params, "max_force": 300.0}
    _speed_relax(R, "soft_landing", 0.5)
    # Action-rate family on the 20-d RESIDUAL (spec 5 v2.4, final review): legs = dphi + dp blocks,
    # wheels = dv block. The decoded 16-d targets would charge the TG's own nominal motion.
    legs, wheels = ("phi", "p"), ("v",)
    for name, func, blocks, weight, relax in (
        ("action_rate", xr.residual_action_rate_l2, legs, R["action_rate"].weight, 0.5),
        ("smoothness", xr.residual_smoothness, legs, R["smoothness"].weight, 0.5),
        ("wheel_action_rate", xr.residual_action_rate_l2, wheels, -0.01, None),
        ("wheel_action_smoothness", xr.residual_smoothness, wheels, -0.005, None),
    ):
        R[name] = RewardTermCfg(func=func, weight=weight,
                                params={"action_name": _TG_ACTION, "blocks": blocks})
        if relax is not None:
            _speed_relax(R, name, relax)
    # The TG imposes the stride.
    for name in ("bound_gait", "wheel_air_time", "stance_retraction"):
        R.pop(name)
    # Clock-indexed guards (0 while the clock is off).
    slip = R["wheel_slip"].params
    R["stance_slip"] = RewardTermCfg(
        func=xr.clock_on_gated, weight=-0.5,
        params={
            "_inner": f"{xr.wheel_slip.__module__}.{xr.wheel_slip.__qualname__}",
            "_clock": _TG_CLOCK,
            "sensor_name": slip["sensor_name"],
            "site_cfg": copy.deepcopy(slip["site_cfg"]),
            "wheel_cfg": copy.deepcopy(slip["wheel_cfg"]),
            "lateral_only": False,
            "max_slip": 1.0,
        },
    )
    R["swing_force"] = RewardTermCfg(
        func=xr.tg_swing_force, weight=-4.0,
        params={"sensor_name": "wheels_ground_contact", "clock_name": _TG_CLOCK},
    )
    R["swing_clear"] = RewardTermCfg(
        func=xr.tg_swing_clear, weight=-1.5,
        params={"height_sensor_name": "foot_terrain_patch", "clock_name": _TG_CLOCK},
    )
    R["stance_load"] = RewardTermCfg(
        func=xr.tg_stance_load, weight=0.5,
        params={"sensor_name": "wheels_ground_contact", "clock_name": _TG_CLOCK},
    )
    # Residual L1 per raw dim, split by type.
    for block, weight in (("phi", -0.05), ("p", -0.01), ("v", -0.01)):
        R[f"tg_residual_{block}"] = RewardTermCfg(
            func=xr.tg_residual_l1, weight=weight,
            params={"action_name": _TG_ACTION, "block": block},
        )


def dhav1w_phase3_tg_teacher_env_cfg(
    play: bool = False,
    clock_mode: str = "sample",
    fixed: tuple[str, float, float, float] = ("bound", 2.5, 0.65, 0.05),
) -> ManagerBasedRlEnvCfg:
    """Stage-5 env driven through the TG (spec 3D): ``GaitTGAction`` + ``gait_clock`` (``clock_mode``
    "sample" for the teacher, "fixed" pins ``fixed = (row, f, s, h_s)``), the re-pointed ``actions``
    observation, the ``teacher`` / ``teacher_critic`` groups, the spec-5 rewards, flat + rough
    terrain only and 20 s episodes. Pushes, payload, noise and delays are stage 5's."""
    from xterra_loco.mjlab.tasks.velocity.mdp.commands import GaitClockCommandCfg
    from xterra_loco.mjlab.tg.action import GaitTGActionCfg

    cfg = dhav1w_phase3_env_cfg(play=play, stage=5)

    # 1. action term and clock. The clock reads the twist's vx at reset and every step, so it is
    #    registered after it (the command manager runs terms in insertion order).
    cfg.actions = {_TG_ACTION: GaitTGActionCfg(entity_name="robot", clock_name=_TG_CLOCK, twist_name="twist")}
    assert "twist" in cfg.commands and _TG_CLOCK not in cfg.commands
    cfg.commands[_TG_CLOCK] = GaitClockCommandCfg(mode=clock_mode, fixed=tuple(fixed), twist_name="twist")

    # 2. the actor / critic `actions` term reads the decoded 16-d action (layouts unchanged).
    for group in ("actor", "critic"):
        terms = cfg.observations[group].terms
        terms["actions"] = dataclasses.replace(terms["actions"], params={"action_name": _TG_ACTION})

    # 3. privileged groups, from the re-pointed terms.
    build_teacher_groups(cfg)

    # 4. rewards, terrain, episodes.
    _tg_teacher_rewards(cfg.rewards)
    gen = cfg.scene.terrain.terrain_generator
    gen.sub_terrains = {name: gen.sub_terrains[name] for name in _TG_TERRAINS}
    for name, proportion in _TG_TERRAINS.items():
        gen.sub_terrains[name].proportion = proportion
    twist = cfg.commands["twist"]
    for attr in ("terrain_speed_caps", "terrain_yaw_caps"):
        caps = getattr(twist, attr, None)
        if caps:
            setattr(twist, attr, {k: v for k, v in caps.items() if k in _TG_TERRAINS})
    if not play:
        cfg.episode_length_s = _TG_EPISODE_S
        _tg_teacher_curriculum(cfg)
    return cfg


_TG_STEPS_PER_ITER = 24
"""``num_steps_per_env`` of ``rl_cfg.dhav1w_phase3_tg_teacher_ppo_runner_cfg`` (the curriculum
terms count iterations from ``common_step_counter``; the runner asserts the two agree)."""


def _tg_teacher_curriculum(cfg: ManagerBasedRlEnvCfg) -> None:
    """Spec 6: teacher-only exam overrides, the sprint lane switched on by the exam cap, and the
    ``sprint_speed`` weight ramp. The stage-5 lane (0.7 on (3.5, 6.0) from the start) becomes
    off / (3.5, 4.5) until ``sprint_lane_switch`` turns it on."""
    from mjlab.managers import CurriculumTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import reward_weight_ramp, sprint_lane_switch

    cfg.curriculum["speed_levels"].params = {
        **cfg.curriculum["speed_levels"].params,
        "max_fall_frac_up": 0.12,
        "max_abs_err_up": 0.50,
        "max_abs_err_down": 0.70,
        "min_fall_frac_down": 0.25,
    }
    twist = cfg.commands["twist"]
    twist.rel_sprint_envs = 0.0
    twist.sprint_range = (3.5, 4.5)
    cfg.curriculum["sprint_lane"] = CurriculumTermCfg(
        func=sprint_lane_switch,
        params={"command_name": "twist", "clock_name": _TG_CLOCK, "cap_on": 3.0, "hi0": 4.5, "hi_step": 0.25,
                "hi_max": _X_SPRINT, "max_deficit": 0.3, "window_iters": 50, "rel_on": 0.7, "lo": 3.5,
                "steps_per_iter": _TG_STEPS_PER_ITER},
    )
    cfg.rewards["sprint_speed"].weight = 0.5
    cfg.curriculum["sprint_weight"] = CurriculumTermCfg(
        func=reward_weight_ramp,
        params={"term_name": "sprint_speed", "w0": 0.5, "w1": 1.0, "span_iters": 1000,
                "steps_per_iter": _TG_STEPS_PER_ITER},
    )


# ================= stage 5d: TG student (spec section 8) =========================================
# The deployable policy: the stage-5 env with its STOCK 8 Pos_* / Vel_* action terms (16-d, deploy
# contract intact), plus the ``gait_clock`` in fixed mode at the probe's pick and the ``teacher``
# group built by ``build_teacher_groups`` from the stock ``actions`` term, which the TG labeller
# reads (``tg.labeller``). Obstacle and slope columns are capped at 3.1 m/s so every command at or
# above the 3.5 m/s routing threshold lands on flat or random_rough, the terrain the TG teacher saw.
STUDENT_GAIT_DEFAULT = "bound,2.5,0.65,0.05"
"""``XT_STUDENT_GAIT`` default: ``row,f,s,h_s`` (row, stride frequency [Hz], swing fraction, lift [m])."""
_STUDENT_TERRAIN_CAPS = {"obstacles": 3.1, "hf_pyramid_slope": 3.1, "hf_pyramid_slope_inv": 3.1}
_GAIT_TOL = 1e-9


def check_student_gait(fixed) -> tuple[str, float, float, float]:
    """``(row, f, s, h_s)`` as a typed tuple; ``ValueError`` unless it is a cell of the v2.1 clock
    library (``commands.GAIT_TABLE``: trot s 0.65-0.70, bound 0.65, f 2.5, h_s 0.04-0.06), the only
    gaits the TG teacher was trained on, whose row runs up to the student's top command (6.0 m/s):
    gallop (v_max 5.0) is refused, the sample-mode teacher never ran it above 5.0."""
    from xterra_loco.mjlab.tasks.velocity.mdp.commands import GAIT_TABLE

    if len(fixed) != 4:
        raise ValueError(f"student gait needs 4 fields (row, f, s, h_s), got {fixed!r}")
    row, f, s, h = str(fixed[0]).strip(), float(fixed[1]), float(fixed[2]), float(fixed[3])
    library = "; ".join(
        f"{name}: f {c[0]}-{c[1]} Hz, s {c[2]}-{c[3]}, h_s {g.h_s[0]}-{g.h_s[1]} m"
        for name, g in GAIT_TABLE.items() for c in g.cells
    )
    if row not in GAIT_TABLE:
        raise ValueError(f"student gait row {row!r} is not in the clock library ({library})")
    gait = GAIT_TABLE[row]
    if gait.v_max < _X_SPRINT:
        raise ValueError(
            f"student gait {row}: the row's v_max {gait.v_max} m/s is below the student's top command "
            f"{_X_SPRINT} m/s; TG labels above {gait.v_max} m/s would come from a cell the teacher never "
            f"trained (the sample-mode clock redraws {row} away there). Pick a trot or bound cell.")
    if not any(c[0] - _GAIT_TOL <= f <= c[1] + _GAIT_TOL and c[2] - _GAIT_TOL <= s <= c[3] + _GAIT_TOL
               for c in gait.cells):
        raise ValueError(f"student gait {row} f={f} s={s} is outside the clock library ({library})")
    if not gait.h_s[0] - _GAIT_TOL <= h <= gait.h_s[1] + _GAIT_TOL:
        raise ValueError(f"student gait {row} h_s={h} is outside the library's h_s range {gait.h_s} "
                         f"({library})")
    return row, f, s, h


def parse_student_gait(spec: str) -> tuple[str, float, float, float]:
    """``"row,f,s,h_s"`` (``XT_STUDENT_GAIT``) -> ``(row, f, s, h_s)``, checked against the library."""
    fields = [x.strip() for x in str(spec).split(",")]
    if len(fields) != 4:
        raise ValueError(f"XT_STUDENT_GAIT must have 4 fields 'row,f,s,h_s', got {spec!r}")
    try:
        f, s, h = (float(x) for x in fields[1:])
    except ValueError as e:
        raise ValueError(f"XT_STUDENT_GAIT {spec!r}: f, s, h_s must be numbers") from e
    return check_student_gait((fields[0], f, s, h))


def dhav1w_phase3_tg_student_env_cfg(
    play: bool = False,
    fixed: tuple[str, float, float, float] = ("bound", 2.5, 0.65, 0.05),
) -> ManagerBasedRlEnvCfg:
    """Stage-5 env for the distilled student (spec 8): stock 8 action terms and actor / critic /
    estimator groups, ``gait_clock`` in fixed mode at ``fixed`` (a library cell), the ``teacher``
    group (385, built from the stock ``actions`` term) for the TG labeller, and (training) the
    obstacle / slope columns capped at 3.1 m/s. No ``teacher_critic``: nothing reads it here."""
    from xterra_loco.mjlab.tasks.velocity.mdp.commands import GaitClockCommandCfg

    fixed = check_student_gait(fixed)
    cfg = dhav1w_phase3_env_cfg(play=play, stage=5)
    assert "twist" in cfg.commands and _TG_CLOCK not in cfg.commands
    # After the twist: the clock reads its vx at reset and every step.
    cfg.commands[_TG_CLOCK] = GaitClockCommandCfg(mode="fixed", fixed=fixed, twist_name="twist")
    build_teacher_groups(cfg)
    del cfg.observations["teacher_critic"]
    if not play:  # play / eval tiles are uncapped (stage 5 sets no caps there either)
        twist = cfg.commands["twist"]
        twist.terrain_speed_caps = {**twist.terrain_speed_caps, **_STUDENT_TERRAIN_CAPS}
    return cfg


def use_eval_contact(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Swap the robot's contact parameters for the evaluator's (``EVAL_COLLISION``: condim-6
    wheels with friction 0.8 / 0.02 / 0.01 and solimp width 0.001, condim-3 body geoms,
    self-collision on). Articulation, sensors, rewards and everything else are untouched.
    A copy of the entity cfg, not an in-place edit: the entity cfg is shared across tasks."""
    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import EVAL_COLLISION

    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, collisions=(EVAL_COLLISION,))
    return cfg


def dhav1w_phase3_eval_contact_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """The Phase3 env (stage from ``XT_STAGE``) on the evaluator's wheel/body contact.

    Why: training used condim-3 wheels with no rolling or torsional friction, the evaluator
    condim 6 with rolling friction 0.01; model_9799 runs 5.79 m/s on the former and 4.65 m/s
    on the latter (scripts/sim_gap_sweep.py). Fine-tune with ``--resume_from`` from a
    checkpoint of the same stage (obs/action widths are identical)."""
    return use_eval_contact(dhav1w_phase3_env_cfg(play=play, stage=stage))


# ================= Phase3-Sprint: speed stack re-weighted for the evaluator's wheels =================
_SPRINT_V0, _SPRINT_V1 = 3.0, 3.5   # the sprint lane starts at 3.5: full gate from its first command


def _sprint_rewards(R: dict) -> None:
    """analysis/reward_audit_stage5.md on the stage-5 speed stack, measured on the EvalContact
    fine-tune (steps 11000-11798): the four touch-priced penalties (soft_landing, GRF-moving,
    wheel_contact_cycles, wheel_air_dwell) summed -0.78 against +0.27 for the four speed rewards,
    wheel_air_time earned 0.003 (mean air time ~0.04 s) and the gate keyed at 3.2->4.2 left a 3.5
    command 70 % penalised. Physics (sim_gap_sweep): above 3.44 m/s a grounded wheel skids and
    brakes, so speed needs light, short contacts and flight."""
    # 1. Gate: full from the lane floor. Every term that carries the gate, whichever spelling.
    for t in R.values():
        for lo, hi in (("_v0", "_v1"), ("speed_v0", "speed_v1"), ("v0", "v1")):
            if lo in t.params:
                t.params = {**t.params, lo: _SPRINT_V0, hi: _SPRINT_V1}
    # 2. Touchdown prices: capped and faded at speed (the TG path's 300 N cap; fade 0.8 not 0.5).
    R["soft_landing"].params = {**R["soft_landing"].params, "max_force": 300.0}
    _speed_relax(R, "soft_landing", 0.8)
    R["soft_landing"].params = {**R["soft_landing"].params, "_v0": _SPRINT_V0, "_v1": _SPRINT_V1}
    R["ground_reaction_force_moving"].params = {
        **R["ground_reaction_force_moving"].params, "reference_force": 250.0,   # 100 N saturates at 1.4 wheels down
    }
    for name in ("action_rate", "smoothness"):
        R[name].params = {**R[name].params, "_relax": 0.8}
    # 3. Speed pays more; flight pays only past a 0.05 s floor (no credit for contact chatter).
    R["sprint_speed"].weight = 2.0
    R["wheel_air_time"].weight = 1.0
    R["wheel_air_time"].params = {**R["wheel_air_time"].params, "min_air": 0.05}
    # 4. The brake itself: |F| x forward skid on grounded wheels, gated by the command.
    R["wheel_brake"] = RewardTermCfg(
        func=xr.wheel_brake, weight=-1e-3,
        params={
            "sensor_name": "wheels_ground_contact",
            "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
            "wheel_cfg": SceneEntityCfg(
                "robot", joint_names=tuple(f"{leg}_wheel_joint" for leg in ("FL", "FR", "RL", "RR")),
                preserve_order=True),
            "command_name": "twist", "v0": _SPRINT_V0, "v1": _SPRINT_V1, "max_slip": 2.0,
        },
    )


def dhav1w_phase3_sprint_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Phase3-EvalContact plus :func:`_sprint_rewards` and looser speed-exam raise gates
    (fall 0.08 -> 0.15, abs err 0.35 -> 0.50: both were shut on 9799's run and on the
    EvalContact fine-tune, which held the cap at 3.3-3.5 with 13-15 % falls at the cap).
    Obs, actions and the actor are the Phase3 ones, so a Phase3 checkpoint resumes into it."""
    cfg = dhav1w_phase3_eval_contact_env_cfg(play=play, stage=stage)
    _sprint_rewards(cfg.rewards)
    if "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params = {
            **cfg.curriculum["speed_levels"].params, "max_fall_frac_up": 0.15, "max_abs_err_up": 0.50,
        }
    return cfg


def dhav1w_phase3_sprint2_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Sprint round 2: the Sprint env with a hysteresis band on the speed exam. The Sprint run
    raised the cap at abs err < 0.50 and lowered it at > 0.50, with the measured at-cap error at
    0.38-0.58, so the cap cycled 3.2 <-> 4.0 (p3_s5f). Demote only above 0.70."""
    cfg = dhav1w_phase3_sprint_env_cfg(play=play, stage=stage)
    if "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params = {
            **cfg.curriculum["speed_levels"].params, "max_abs_err_down": 0.70,
        }
    return cfg


# ================= Phase3-Course (Run 1): slow down by itself on stairs / obstacles =================
_COURSE_TARGET_CAPS = {"stairs": 1.0, "obstacles": 1.5, "random_rough": 4.5}
"""Target ||v_xy|| per column [m/s]. stairs 1.0: the stair speed every stage-5 checkpoint was
trained at; obstacles 1.5: 10600 crossed the course blocks at 1.53 m/s at cmd 2 and 7800 at 1.15
at cmd 5 (analysis/course_diag); random_rough 4.5: the old command cap, now a target cap."""
_COURSE_CAP_RANGES = {"stairs": (1.0, 3.0), "obstacles": (1.5, 3.0), "random_rough": (4.5, 6.0)}
"""(start, ceiling) of each column's target cap [m/s]: the cap starts at _COURSE_TARGET_CAPS and
rises 0.25 m/s at a time while the robots on that column's exam tiles fall no more often than on
flat tiles and keep up with the capped target (``terrain_target_caps_from_falls``). Ceilings are
design choices: stairs and obstacles stop at 3.0, the speed where `speed_relaxed` (3.0 -> 3.5)
would start cutting the smoothness / posture penalties again, so they stay at full weight there;
rough 6.0 = sprint top (relaxed as in Sprint2)."""
_COURSE_EXAM_MIN_ROW = {"stairs": 13, "obstacles": 9, "random_rough": 10}
"""First terrain row (of 20) whose tiles count towards a column's cap exam: the rows at or near
the evaluator course. Stage-5 stairs riser 0.05 + 0.07 * row / 19 m: row 13 = 9.8 cm, row 14 =
10.2 cm (the course's stairs are 10 cm). Obstacles 0.02 + 0.18 * row / 19 m: row 9 = 10.5 cm (the course's blocks are
10-20 cm). Rough noise 0.005 + 0.095 * row / 19 m: row 10 = 5.5 cm. Easier rows still train; they
just cannot earn speed."""
_COURSE_CAP_EXAM = {"promote_margin": 0.10, "demote_margin": 0.25,
                    "min_exposure_episodes": 100.0, "min_capped_episodes": 25.0}
"""Hazard margins (falls per 30 s on the tiles, over flat's) and the data a column needs before
it is judged, from model_11800 run in this env (analysis/run2_calib, 1024 envs x 3000 steps,
fleet rows sampled from the checkpoint). Observing the CAPPED command (a stand-in for a policy
that has learned to slow): flat 0.045, stairs exam rows 0.113 (progress 0.83), obstacles 0.067
(0.97), rough 0.284 (0.80) -- stairs and obstacles pass flat + 0.10, so the bar is reachable; rough
at 4.5 m/s does not yet. Observing the raw command (Run 2's start): stairs 2.00, obstacles 0.41.
At 4096 envs one 1500-step window holds ~460 episodes of stairs exam exposure and ~240 capped,
so 100 / 25 is met every window and a hazard of 0.1 is measured to about +-0.015."""
_COURSE_SPRINT_TERRAINS = ("flat", "random_rough", "obstacles", "stairs")
_COURSE_OBSTACLE_HEIGHT = (0.02, 0.20)   # course blocks are 10-20 cm; Sprint trained 2-10 cm


def dhav1w_phase3_course_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Sprint2 + a terrain-capped TARGET command for the rewards (analysis/course_diag).

    The observed twist command is no longer capped on stairs / rough tiles and the sprint lane
    (3.5-6 m/s, straight) also runs on obstacles and stairs, so the policy sees course-like
    commands there. Every reward reads ``twist_target`` instead: ``command`` with ||xy||
    capped by the column of the tile UNDER the robot (Run 2; Run 1 used the spawn tile, wrong
    for a sprinter that crosses ~6 tiles of 24 m per episode). So on stairs a 5 m/s command pays for
    1.0 m/s, ``sprint_speed`` / the speed gate see 1.0 (no sprint pay, no wheel-brake or
    flight terms) and the speed-relaxed smoothness / posture penalties stay at full weight.
    The terrain exam's expected displacement follows the target too, so slowing on stairs
    is not demoted. The speed exam (flat, uncapped) and all obs groups are unchanged.
    """
    from mjlab.managers import CurriculumTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp.commands import TwistTargetCommandCfg
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import terrain_target_caps_from_falls

    cfg = dhav1w_phase3_sprint2_env_cfg(play=play, stage=stage)
    tw = cfg.commands["twist"]
    tw.terrain_speed_caps = {k: v for k, v in tw.terrain_speed_caps.items()
                             if k not in _COURSE_TARGET_CAPS}
    tw.terrain_target_caps = dict(_COURSE_TARGET_CAPS)
    tw.sprint_terrains = _COURSE_SPRINT_TERRAINS
    cfg.commands["twist_target"] = TwistTargetCommandCfg(source="twist")
    for t in cfg.rewards.values():
        for k in ("command_name", "_cmd"):
            if t.params.get(k) == "twist":
                t.params = {**t.params, k: "twist_target"}
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None and "obstacles" in gen.sub_terrains:
        gen.sub_terrains["obstacles"].obstacle_height_range = _COURSE_OBSTACLE_HEIGHT
    if not play:
        # FIRST in the curriculum: terrain_levels_tracking moves the resetting envs'
        # env_origins to their new tile, and this term measures progress from them.
        episode_steps = int(round(cfg.episode_length_s / (cfg.sim.mujoco.timestep * cfg.decimation)))
        caps_term = CurriculumTermCfg(
            func=terrain_target_caps_from_falls,
            params={"command_name": "twist", "caps": dict(_COURSE_CAP_RANGES), "step": 0.25,
                    "ref_terrain": "flat", "exam_min_row": dict(_COURSE_EXAM_MIN_ROW),
                    **_COURSE_CAP_EXAM,
                    "min_progress": 0.8, "min_progress_by_terrain": {"stairs": 0.6},
                    "episode_steps": episode_steps, "cooldown_steps": episode_steps},
        )
        cfg.curriculum = {"terrain_target_caps": caps_term, **cfg.curriculum}
    return cfg


# ================= Phase3-Turn (Run 3): slow to turn, turns at speed, course-like pushes =================
_TURN_ACCEL_BUDGET = 1.0
"""[m/s^2] Target ||v_xy|| * |wz_cmd| ceiling. The course operator holds the test speed through
a 1.4 m corridor with a 90 deg turn and caps yaw at 1 rad/s; model_14799 alone in it (no push)
finished at 1.0 and 1.2 m/s (0.34 s of wall contact at 1.2), stuck at 1.5, fell at 2.0
(analysis/run3). 1.0 leaves room for braking late. The suite's flat_turn (2.0, 0, 0.6) asks
1.2, so its target becomes 1.67 m/s; the dash (wz = 0) is never capped."""
_SPRINT_TURN_FRAC = 0.35
"""Share of sprint envs that also turn (report B2: 35 %). The rest stay straight for the dash."""
_SPRINT_TURN_WZ = (0.0, 1.0)
"""|wz| of a turning sprint env [rad/s], the operator's full range. With the 1.0 budget about
70 % of them have a target under the 3.5 m/s sprint floor: braking from 3.5-6 m/s into a turn."""
_SPRINT_YAW_STD = 0.25
"""[rad/s] Sprint pay x exp(-(wz - wz_cmd)^2 / 0.25^2) on turning commands (report B2)."""
_PUSH_LATERAL_FRAC = 0.5
_PUSH_DURATION_S = (0.1, 0.15)
"""Half the pushes straight at the robot's side, 0.10-0.15 s at the same 150-250 N: 15-37.5 N*s.
The PS push is 250 N x 0.1 s (25 N*s); the course's is 150 N x 0.2 s (30 N*s) to the side, which
at 2 m/s rolled 14799 to -43 deg and spun it at +2.5 rad/s."""


def dhav1w_phase3_turn_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Phase3-Course + (Run 3) a lateral-acceleration budget on the TARGET speed, turns in the
    sprint lane, yaw-respecting sprint pay, and side pushes.

    The course operator commands the test speed and up to 1 rad/s of yaw everywhere, including
    a 1.4 m corridor with a 90 deg turn. A blind policy cannot see the walls, but it can see a
    saturated yaw command: the target ``||v_xy||`` is capped at ``_TURN_ACCEL_BUDGET / |wz|``
    (the tighter of this and the terrain cap), so a 3 m/s, 1 rad/s command pays for 1 m/s. The
    same cap brings it back to the line after a push, when the operator saturates the yaw
    command again. The dash (wz = 0), every obs group and Run 2's terrain caps are unchanged.
    """
    cfg = dhav1w_phase3_course_env_cfg(play=play, stage=stage)
    tw = cfg.commands["twist"]
    tw.turn_accel_budget = _TURN_ACCEL_BUDGET
    tw.sprint_turn_frac = _SPRINT_TURN_FRAC
    tw.sprint_turn_wz = _SPRINT_TURN_WZ
    if "sprint_speed" in cfg.rewards:
        r = cfg.rewards["sprint_speed"]
        r.params = {**r.params, "yaw_std": _SPRINT_YAW_STD}
    push = cfg.events.get("push_force")
    if push is not None:
        push.params = {**push.params, "lateral_frac": _PUSH_LATERAL_FRAC,
                       "duration_s": _PUSH_DURATION_S}
    return cfg


# ================= Phase3-Robust (Run 4): long stairs, bars, the dash lane, the trot's brake =================
# docs/superpowers/specs/2026-11-09-run4-robust-design.md. Run 3 (Turn) fixed the corridor and
# the push but lost stairs (15800: 4/18 probe falls), hurdles (17000 stalls on the 12 cm bars)
# and, in most checkpoints, the dash (29 of 31 slower than 14799's 19.46 s).
_ROBUST_STAIR_MAX_STEPS = 12
"""Risers per staircase at difficulty 1 (was 4). The suite's stairs scenes are 64 consecutive
10 cm risers with 0.2 m treads and every probe fall of Run 3 happens 35-40 risers in; the exam
rows (>= 13) now hold 9-12 risers of 9.8-12 cm. Hill width at the top: 11 x 0.2 x 2 + 1.2 =
5.6 m, one hill per 24 m tile."""
_ROBUST_BARS = dict(proportion=0.10, bar_height_range=(0.04, 0.15), bar_depth_range=(0.05, 0.10),
                    spacing_range=(1.5, 2.5))
"""The course's hurdles: 12 cm x 5 cm bars 2 m apart (18 cm in HARD). Row 10 of 20 = 0.098 m."""
_ROBUST_PROPORTIONS = {"flat": 0.30, "random_rough": 0.175, "hf_pyramid_slope": 0.025,
                       "hf_pyramid_slope_inv": 0.025, "obstacles": 0.175, "stairs": 0.20, "bars": 0.10}
"""Spawn shares (one column per sub-terrain in curriculum mode). No evaluator scene has a slope;
the suite and course are stairs, blocks, bars, uneven ground, drops, pushes and the corridor."""
_ROBUST_BARS_CAP = (1.5, 3.0)
_ROBUST_BARS_EXAM_ROW = 10
_DASH_FRAC = 0.25
"""Share of the flat-spawned envs (~7.5 % of the fleet) in the dash lane."""
_DASH_RANGE = (5.0, 6.0)
_DASH_WINDOW_S = 18.0
"""Dash metric window: 100 m at 14799's 5.14 m/s is 19.5 s; 18 s from the standing start."""
_ROBUST_SPRINT_TURN_FRAC = 0.20
"""Was 0.35 in Run 3: more straight sprint samples; the normal lane turns under the same budget."""
_ROBUST_WHEEL_BRAKE_W = -3e-3
"""Was -1e-3 (logged -0.008 fleet-wide, ~-0.04 per sprint step). Two front wheels dragged at
110 N and a 2 m/s skid now cost ~1.3 per step against the ~1.0 per step that 0.5 m/s more
cruise pays through sprint_speed: the nose-down dragging gait (16600: 4.92 m/s, front wheels
never airborne, pitch 15 deg) loses to the trot (13500: 5.63 m/s, pitch 2 deg)."""


def dhav1w_phase3_robust_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Phase3-Turn + (Run 4) staircases of up to 12 risers, a bars column (the course's hurdles),
    a dash lane that holds a 5-6 m/s command from the standing start of every episode and logs
    the mean speed of its first 18 s, fewer turning sprint envs, a 3x brake penalty on dragged
    wheels and no bound reward (the fast gait is the trot). Obs groups, actions, the actor and
    deploy.yaml are unchanged, so a Turn checkpoint resumes into it (the runner keeps every
    env's terrain level across the 6 -> 7 column change)."""
    cfg = dhav1w_phase3_turn_env_cfg(play=play, stage=stage)
    gen = cfg.scene.terrain.terrain_generator
    subs = dict(gen.sub_terrains)
    subs["stairs"] = dataclasses.replace(subs["stairs"], max_steps=_ROBUST_STAIR_MAX_STEPS)
    subs["bars"] = BoxBarsTerrainCfg(**_ROBUST_BARS)
    for name, prop in _ROBUST_PROPORTIONS.items():
        subs[name] = dataclasses.replace(subs[name], proportion=prop)
    gen.sub_terrains = subs
    tw = cfg.commands["twist"]
    tw.terrain_target_caps = {**tw.terrain_target_caps, "bars": _ROBUST_BARS_CAP[0]}
    if not play:
        tw.rel_dash_envs = _DASH_FRAC
        tw.dash_range = _DASH_RANGE
        tw.dash_terrains = ("flat",)
        tw.dash_window_s = _DASH_WINDOW_S
        tw.sprint_turn_frac = _ROBUST_SPRINT_TURN_FRAC
        tw.sprint_terrains = tuple(tw.sprint_terrains) + ("bars",)
        caps_term = cfg.curriculum["terrain_target_caps"]
        caps_term.params = {
            **caps_term.params,
            "caps": {**caps_term.params["caps"], "bars": _ROBUST_BARS_CAP},
            "exam_min_row": {**caps_term.params["exam_min_row"], "bars": _ROBUST_BARS_EXAM_ROW},
        }
    R = cfg.rewards
    R["wheel_brake"].weight = _ROBUST_WHEEL_BRAKE_W
    R.pop("bound_gait", None)
    return cfg
