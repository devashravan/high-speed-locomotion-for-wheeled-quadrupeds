"""dhav1w ``phase3`` env: Phase2 + steps, energy, turning and sideways fixes.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3``. Builds on
:func:`.phase2_env_cfg.dhav1w_phase2_env_cfg`, so Phase2 (and the
``runs/p2_run5/model_3500`` it produced) stays reproducible. Observation and
action widths are unchanged, so every stage resumes from the previous one.

Stages are CUMULATIVE and chosen with the env var ``XT_STAGE`` (1-5, default 5),
read when the task is registered (i.e. at import):

1. Cheap fixes + match the PS envelope + energy:
   - directional_progress pays at most 1.05 * |cmd_xy| (no overshoot bonus).
   - energy_cot = sum_16 max(0, tau*qdot) / (m g max(|v_cmd|, 0.5)), weight -0.05
     (-0.1 at stage 5).
   - wheel_slip (sideways scrub only), joint_torque_rate_l2,
     joint_pos_limits (parity rewards).
   - yaw tracking std back to clip(0.4|cmd|, 0.1, 0.5) (tight near zero).
   - axis-only lane down to 10% of the axis cap (slow turns / sidesteps).
   - pushes up to +-0.8 m/s in x/y at stage 1 (adaptation step), +-1.1 m/s
     (PS 250 N x 0.1 s) from stage 2; payload COM +-0.07 m x/y and
     -0.03..+0.14 m z (PS envelope).
   - speed gate: raising also needs a mean absolute at-cap error < 0.35 m/s,
     and the cap is lowered while that error is > 0.50 m/s.
   - wheel friction by terrain type, per wheel, re-drawn at every reset
     (replaces one startup draw of 0.25-1.5 shared by all four wheels).
   - wheel command delay 1-4 physics steps (5-20 ms), as the legs.
2. Individual steps: a 6th terrain column of curbs 1 -> 11 cm (2 m apart,
   height by level) + stall-recovery reward + wheel-lift relaxed when stalled.
3. Sideways: diagonal-trot guidance under lateral commands; touchdown and
   landing penalties relaxed under lateral commands.
4. Nominal wheel speeds inside the actor (skid-steer feed-forward, ramped in).
5. Hardware polish (runner cfg): entropy 0.001, std cap 0.4; energy weight -0.1.
"""

import dataclasses
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains import BoxInvertedPyramidStairsTerrainCfg

from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES, LEG_JOINT_NAMES
from .phase2_env_cfg import dhav1w_phase2_env_cfg


def phase3_stage() -> int:
    """The active stage, from ``XT_STAGE`` (default 5 = everything)."""
    return max(1, min(5, int(os.environ.get("XT_STAGE", "5"))))


_STEP_HEIGHT = (0.01, 0.11)   # m, terrain level 0 -> top
_STEP_TREAD = 2.0             # m between curbs
_ROBOT_MASS_KG = 22.9

# Wheel friction (absolute, tangential) by terrain column. Slopes start at 0.6:
# holding 25 deg needs mu > tan(25) = 0.47, so lower values only teach sliding.
# Flat keeps the low end (smooth/wet floors); rough ground is grippier.
_FRICTION_BY_TERRAIN = {
    "flat": (0.3, 1.2),
    "random_rough": (0.5, 1.5),
    "hf_pyramid_slope": (0.6, 1.5),
    "hf_pyramid_slope_inv": (0.6, 1.5),
    "obstacles": (0.6, 1.5),
    "steps": (0.6, 1.5),
}
_FRICTION_DEFAULT = (0.25, 1.5)
_WHEEL_DELAY_STEPS = (1, 4)   # physics steps of 5 ms, same as the legs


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
        weight=-0.1 if stage >= 5 else -0.05,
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
            "x": (-1.1, 1.1) if stage >= 2 else (-0.8, 0.8),
            "y": (-1.1, 1.1) if stage >= 2 else (-0.8, 0.8),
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
        # Friction by terrain type, per wheel, every reset (replaces the
        # startup-only foot_friction draw shared by the four wheels).
        old = cfg.events.pop("foot_friction")
        cfg.events["wheel_friction"] = EventTermCfg(
            func=xdr.wheel_friction_by_terrain,
            mode="reset",
            params={
                "ranges_by_terrain": dict(_FRICTION_BY_TERRAIN),
                "default_range": _FRICTION_DEFAULT,
                "asset_cfg": old.params["asset_cfg"],
                "shared_random": False,
            },
        )
        # Wheel command delay, as the legs already have (training only; the
        # play/eval articulation has no delay for any joint). The robot cfg's
        # articulation is a module-level object shared by every task, so build
        # NEW entity/articulation cfgs instead of editing it in place.
        robot = cfg.scene.entities["robot"]
        art = robot.articulation
        cfg.scene.entities["robot"] = dataclasses.replace(
            robot,
            articulation=dataclasses.replace(
                art,
                actuators=tuple(
                    dataclasses.replace(
                        a,
                        delay_min_lag=_WHEEL_DELAY_STEPS[0],
                        delay_max_lag=_WHEEL_DELAY_STEPS[1],
                    )
                    if any("wheel" in e for e in a.target_names_expr) else a
                    for a in art.actuators
                ),
            ),
        )

    # ================= stage 2: individual steps =================
    if stage >= 2:
        gen = cfg.scene.terrain.terrain_generator
        subs = dict(gen.sub_terrains)
        subs["random_rough"].proportion = 0.20
        subs["obstacles"].proportion = 0.15
        # Appended LAST so the existing column ids keep their meaning.
        # Inverted pyramid: spawn in the low centre, drive outward up separate
        # curbs _STEP_TREAD apart; the rise scales with the terrain level.
        subs["steps"] = BoxInvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=_STEP_HEIGHT,
            step_width=_STEP_TREAD,
            platform_width=3.0,
        )
        gen.sub_terrains = subs
        R["lift_limb_on_face"] = RewardTermCfg(
            func=gpr.lift_limb_on_face_contact, weight=0.5,
            params={
                "sensor_name": "wheels_ground_contact",
                "asset_cfg": axles,
                "command_name": "twist",
                "projected_velocity_frac": 0.3,
            },
        )
        R["wheel_air_dwell"].params = {
            **R["wheel_air_dwell"].params,
            "command_name": "twist",
            "stall_relax": 0.8,
            "stall_relax_hold": 0.5,
        }

    # ================= stage 3: sideways =================
    if stage >= 3:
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

    # Stage 4 lives in the actor (rl_cfg); stage 5 in the PPO cfg and energy weight.
    return cfg
