"""dhav1w ``new`` env: Phase1 high-speed + soumil_old's Phase2 and Phase3 stages 1-4.

Builds on :func:`.phase1_highspeed_env_cfg.dhav1w_phase1_highspeed_env_cfg`.
Every setting holds its FINAL value from soumil_old's ``phase2_env_cfg.py``
followed by ``phase3_env_cfg.py`` at ``XT_STAGE=4`` (the config model_7800 was
trained with). Terms a later stage replaced are not here (see "Dropped"). The
actor observations, actions and deploy contract are untouched. The velocity
estimator's ``estimator_target`` group is NOT added here; a task that uses the
estimator adds it on top.

Scene
  - ``base_clearance`` terrain-height sensor under the base (height above
    terrain for ``base_height``, the pose command and ``terrain_rise``).
  - ``leg_terrain_contact`` and ``self_contact`` contact sensors (reward-only).
  - Self-collisions ON: robot geoms collide with each other (conaffinity 1), as
    in the MJCF that sim2sim and xTerra's evaluator load.
  - Terrain: the 2 m drop column becomes 2-10 cm discrete obstacles; a
    ``stairs`` column (``BoxStairHillsTerrainCfg``: 5-12 cm risers, 0.20-0.40 m
    treads, up to 4 steps per staircase) is appended LAST so the existing
    column ids keep their meaning; rough 0.20, slopes 0.10 + 0.10.
Simulation
  - 30 s episodes (training).
Commands
  - twist: resampled every 4.5 s; lateral +-0.5 m/s; 10 % probe lane just
    above the speed cap; 15 % pure-turn / pure-sidestep lane (down to 10 % of
    the axis cap); heading envs 0.3; speed scoring waits 1 s after each
    resample; on the stairs column ||cmd_xy|| <= 1.0 m/s and |wz| <= 0.3 rad/s.
  - base_pose: pinned to the nominal stance, height measured above terrain.
Terminations
  - ``fell_over`` at 70 deg pitch/roll (the hardware safety cutoff).
Rewards
  - Tracking stds and the progress cap sized for a 4.0 m/s ceiling; progress
    paid at most 1.05 x |cmd_xy|. Yaw std 0.1-0.5 + linear yaw term; lateral
    std 0.5 + linear lateral term at weight 1.0.
  - ``base_height`` above terrain, error clamped at 0.3 m.
  - Sideways wheel slip, joint torque rate, joint position limits.
  - Bounded, tracking-gated energy bonus ``energy_eff`` (+0.5).
  - Thigh/calf load on terrain and self-collisions (-1 each).
  - Stair stepping keyed on a per-wheel riser flag: ``riser_lift`` (+1),
    ``riser_push`` (-1), ``pair_double_lift`` (-1), ``terrain_rise`` (+3),
    ``heading_hold`` (-0.5); while flagged, air dwell, joint pose and
    touchdown penalties are relaxed.
  - Wheel air dwell relaxed under lateral/yaw commands and while stalled.
Events
  - PS push as a force: 150-250 N horizontal for 0.1 s every 5-10 s
    (replaces the velocity kick).
  - Payload drawn once per episode, COM +-7 cm x/y, -3..+14 cm z.
  - Wheel friction 0.25-1.5.
  - Constant yaw moment per episode, U(-1.5, 1.5) N m (0 in 30 % of envs).
Curriculum
  - ``terrain_levels_tracking``: promote at 90 % of the commanded displacement
    (50 % on the stairs column), demote below 40 % or on a fall.
  - ``speed_from_tracking``: forward cap 0.5 -> 4.0 m/s in 0.1 steps, judged on
    the flat column, reverse capped at 1.0 m/s.

Dropped (replaced by a later stage in soumil_old):
  velocity-kick push (phase2, stage 1), ``energy_cot`` penalty (stage 1),
  ``lift_limb_on_face``, ``body_lift_when_stalled``, ``wheel_stumble``
  (stage 2), stage-2 stair geometry and its 1.5 m/s cap, interval payload
  redraw (stage 1).
"""

import dataclasses
import math
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import CurriculumTermCfg, EventTermCfg, TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    TerrainHeightSensorCfg,
)
from mjlab.terrains import HfDiscreteObstaclesTerrainCfg

from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    UniformBasePoseCommandCfg,
    XTerraVelocityCommandCfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import (
    speed_from_tracking,
    terrain_levels_tracking,
)
from xterra_loco.mjlab.terrains import BoxStairHillsTerrainCfg

from .env_cfgs import AXLE_SITES, LEG_JOINT_NAMES
from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg

_EPISODE_LENGTH_S = 30.0
_TWIST_RESAMPLE_S = 4.5
_X_MIN = 0.5
_X_MAX = 4.0
_X_REVERSE = 1.0
_TRACK_K = 0.4  # std = clip(k*|cmd|, std_min, std_max) in the percmd kernels
_FALL_ANGLE_DEG = 70.0
_Y_MAX = 0.5        # m/s lateral command envelope
_SETTLE_S = 1.0     # speed-gate settle window after each twist resample
_STEP_HEIGHT = (0.05, 0.12)   # m stair riser, terrain level 0 -> top
_TREAD = (0.20, 0.40)         # m stair tread
_STAIR_MAX_STEPS = 4          # risers per staircase at the top level (1 at level 0)
_STAIRS_SPEED_CAP = 1.0       # m/s, max ||cmd_xy|| on the stairs column
_STAIRS_YAW_CAP = 0.3         # rad/s, max |wz| on the stairs column
_ROBOT_MASS_KG = 22.9
_LEGS = ("FL", "FR", "RL", "RR")


def dhav1w_new_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)
    R = cfg.rewards
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES)

    # ================= scene: sensors =================
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        # Height above terrain under the base (mean of a 0.4 x 0.2 m grid).
        TerrainHeightSensorCfg(
            name="base_clearance",
            frame=(ObjRef(type="body", name="base", entity="robot"),),
            pattern=xo.ElevatedPatternCfg(
                inner=GridPatternCfg(size=(0.4, 0.2), resolution=0.1),
                origin_height=2.0,
            ),
            max_distance=8.0,
            include_geom_groups=(0,),
            ray_alignment="yaw",
            reduction="mean",
        ),
        # Contacts that must not happen (reward-only sensors).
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
            history_length=4,
        ),
    )

    # ================= scene: self-collisions ON =================
    # The robot entity's CollisionCfg sets conaffinity 0 (robot geoms only
    # collide with the terrain), so in training the legs passed through each
    # other freely, while the MJCF that sim2sim and xTerra's evaluator load
    # collides every leg geom with every other. Copies, not in-place edits:
    # the entity cfg is shared with the other tasks.
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = dataclasses.replace(
        robot,
        collisions=tuple(dataclasses.replace(c, conaffinity=1) for c in robot.collisions),
    )

    # ================= scene: terrain =================
    # The 2 m drop column (no cliffs in the PS) becomes 2-10 cm discrete
    # obstacles, the PS's obstacle envelope; same proportion, same column.
    gen = cfg.scene.terrain.terrain_generator
    gen.sub_terrains = {
        (k if k != "drop2m" else "obstacles"): (
            v if k != "drop2m" else HfDiscreteObstaclesTerrainCfg(
                proportion=v.proportion,
                obstacle_height_mode="choice",
                obstacle_width_range=(0.3, 1.0),
                obstacle_height_range=(0.02, 0.10),
                num_obstacles=150,
                platform_width=3.0,
                horizontal_scale=0.2,
            )
        )
        for k, v in gen.sub_terrains.items()
    }
    subs = dict(gen.sub_terrains)
    subs["random_rough"].proportion = 0.20
    subs["hf_pyramid_slope"].proportion = 0.10
    subs["hf_pyramid_slope_inv"].proportion = 0.10
    # Appended LAST so the existing column ids keep their meaning.
    subs["stairs"] = BoxStairHillsTerrainCfg(
        proportion=0.20,
        step_height_range=_STEP_HEIGHT,
        max_steps=_STAIR_MAX_STEPS,
        tread_range=_TREAD,
    )
    gen.sub_terrains = subs

    # ================= commands: base pose =================
    # Pinned to nominal (the RC only sends velocity, so deploy is always
    # nominal); the obs term stays, so the actor input is unchanged.
    pose = cfg.commands["base_pose"]
    assert isinstance(pose, UniformBasePoseCommandCfg)
    pose.height_sensor_name = "base_clearance"
    pose.ranges.height = (0.0, 0.0)
    pose.ranges.pitch = (0.0, 0.0)
    pose.ranges.roll = (0.0, 0.0)
    pose.rel_default_envs = 1.0

    # ================= terminations =================
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=envs_mdp.bad_orientation,
        params={"limit_angle": math.radians(_FALL_ANGLE_DEG)},
    )

    # ================= rewards =================
    # Tracking kernels / progress cap sized for the 4.0 m/s ceiling.
    for _term, _std_max in (("track_lin_vel_x", _TRACK_K * _X_MAX),
                            ("track_avg_lin_vel_xy", 0.27 * _X_MAX)):
        R[_term].params = {**R[_term].params, "std_max": _std_max}
    # Progress paid at most 1.05 x |cmd_xy| (no overshoot bonus).
    R["directional_progress"].params = {
        **R["directional_progress"].params,
        "max_progress_rate": _X_MAX,
        "cmd_cap_factor": 1.05,
    }
    # Yaw: tight near zero, linear term for a gradient at large errors.
    R["track_ang_vel_z"].params = {
        **R["track_ang_vel_z"].params, "std_min": 0.1, "std_max": 0.5,
    }
    R["track_ang_vel_z_lin"] = RewardTermCfg(
        func=xr.track_ang_vel_z_lin,
        weight=1.0,
        params={"command_name": "twist", "scale": 1.5},
    )
    # Lateral: fixed std 0.5, linear term at weight 1.0.
    R["track_lin_vel_y"].params = {
        **R["track_lin_vel_y"].params, "std_min": 0.5, "std_max": 0.5,
    }
    R["track_lin_vel_y_lin"].weight = 1.0
    R["track_lin_vel_y_lin"].params = {**R["track_lin_vel_y_lin"].params, "scale": 1.0}
    # Height above terrain, error clamped.
    R["base_height"].params = {
        **R["base_height"].params,
        "height_sensor_name": "base_clearance",
        "max_error": 0.3,
    }
    # Sideways wheel scrub only.
    R["wheel_slip"] = RewardTermCfg(
        func=xr.wheel_slip, weight=-0.05,
        params={
            "sensor_name": "wheels_ground_contact",
            "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
            "wheel_cfg": SceneEntityCfg(
                "robot",
                joint_names=tuple(f"{leg}_wheel_joint" for leg in _LEGS),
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
    # Bounded, tracking-gated energy bonus.
    R["energy_eff"] = RewardTermCfg(
        func=xr.cot_efficiency,
        weight=0.5,
        params={"command_name": "twist", "mass_kg": _ROBOT_MASS_KG,
                "min_speed": 0.5, "cot_scale": 0.4},
    )
    # Contacts that must not happen.
    R["leg_terrain_contact"] = RewardTermCfg(
        func=gpr.undesired_load_bearing_contacts, weight=-1.0,
        params={"sensor_name": "leg_terrain_contact", "threshold": 5.0,
                "horizontal_ratio": 1.0, "any_direction_threshold": 100.0},
    )
    R["self_collision"] = RewardTermCfg(
        func=xr.contact_count, weight=-1.0,
        params={"sensor_name": "self_contact"},
    )
    # Stair stepping, keyed on a per-wheel riser flag (rewards.riser_state).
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
    # Wheel lift: relaxed under lateral/yaw commands, while stalled, and while
    # a riser is flagged.
    R["wheel_air_dwell"].params = {
        **R["wheel_air_dwell"].params,
        "relax_max": 0.9,
        "vy_ref": 0.4,
        "command_name": "twist",
        "stall_relax": 0.8,
        "stall_relax_hold": 0.5,
        "riser_relax": 0.8,
        "riser_ramp": 0.30,
    }
    R["joint_pos_penalty"].params = {**R["joint_pos_penalty"].params, "riser_relax": 0.6}
    R["wheel_contact_cycles"].params = {**R["wheel_contact_cycles"].params, "riser_relax": 0.8}

    if play:
        # Play shows the TRAINED envelope (phase1's play pins vx=1, vy=wz=0).
        # The viser joystick sizes its sliders from these maxima and rejects a
        # 0 max, so zero y/yaw ranges crashed the viewer at startup.
        twist = cfg.commands["twist"]
        assert isinstance(twist, XTerraVelocityCommandCfg)
        twist.ranges.lin_vel_x = (-_X_REVERSE, _X_MAX)
        twist.ranges.lin_vel_y = (-_Y_MAX, _Y_MAX)
        twist.ranges.ang_vel_z = (-1.0, 1.0)
        twist.resampling_time_range = (_TWIST_RESAMPLE_S, _TWIST_RESAMPLE_S)
        # Viewer testing without the viser joystick (native window):
        #   XT_PLAY_CMD="vx,vy,wz"  pins every env to that command
        #   XT_PLAY_FLAT=1          replaces the terrain grid with a plane
        pinned = os.environ.get("XT_PLAY_CMD", "").strip()
        if pinned:
            vx, vy, wz = (float(v) for v in pinned.split(","))
            twist.ranges.lin_vel_x = (vx, vx)
            twist.ranges.lin_vel_y = (vy, vy)
            twist.ranges.ang_vel_z = (wz, wz)
            twist.heading_command = False
            twist.rel_heading_envs = 0.0
            twist.rel_standing_envs = 0.0
            twist.resampling_time_range = (1.0e9, 1.0e9)
        if os.environ.get("XT_PLAY_FLAT", "") not in ("", "0"):
            cfg.scene.terrain.terrain_type = "plane"
            cfg.scene.terrain.terrain_generator = None
        return cfg

    # ================= simulation =================
    cfg.episode_length_s = _EPISODE_LENGTH_S

    # ================= commands: twist (training) =================
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.resampling_time_range = (_TWIST_RESAMPLE_S, _TWIST_RESAMPLE_S)
    twist.ranges.lin_vel_x = (-_X_MIN, _X_MIN)  # starting box; owned by speed_levels
    twist.ranges.lin_vel_y = (-_Y_MAX, _Y_MAX)
    twist.rel_probe_envs = 0.10
    twist.band_settle_s = _SETTLE_S
    twist.rel_axis_only_envs = 0.15
    twist.axis_only_min_frac = 0.1
    twist.rel_heading_envs = 0.3
    twist.terrain_speed_caps = {"stairs": _STAIRS_SPEED_CAP}
    twist.terrain_yaw_caps = {"stairs": _STAIRS_YAW_CAP}

    # ================= events (training) =================
    cfg.events["foot_friction"].params["ranges"] = (0.25, 1.5)
    # The PS push as a force (mass-dependent), not a velocity kick.
    cfg.events.pop("push_robot", None)
    cfg.events["push_force"] = EventTermCfg(
        func=xdr.horizontal_push_impulse,
        mode="step",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
            "force_magnitude": (150.0, 250.0),
            "duration_s": (0.1, 0.1),
            "cooldown_s": (5.0, 10.0),
        },
    )
    # Payload: one draw per episode, as on the robot; PS COM envelope.
    inertia = cfg.events.get("base_inertia")
    if inertia is not None:
        inertia.mode = "reset"
        inertia.interval_range_s = None
        inertia.params = {
            **inertia.params,
            "t1_range": (-0.07, 0.07),
            "t2_range": (-0.07, 0.07),
            "t3_range": (-0.03, 0.14),
            "fixed_zero": False,
        }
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

    # ================= curriculum (training) =================
    cfg.curriculum = {
        "terrain_levels": CurriculumTermCfg(
            func=terrain_levels_tracking,
            params={
                "command_name": "twist",
                "promote_ratio": 0.9,
                "demote_ratio": 0.4,
                "min_expected_m": 4.0,
                "promote_ratio_by_terrain": {"stairs": 0.5},
            },
        ),
        "speed_levels": CurriculumTermCfg(
            func=speed_from_tracking,
            params={
                "command_name": "twist",
                "x_min": _X_MIN,
                "x_max": _X_MAX,
                "x_reverse": _X_REVERSE,
                "step": 0.1,
                "promote_err": 0.20,
                "demote_err": 0.40,
                # Judged on the FLAT column only, >= 200 episodes and 50k
                # at-cap steps per window; a 0.15 m/s mean error also passes.
                "max_fall_frac_up": 0.08,
                "min_fall_frac_down": 0.20,
                "min_count": 50000,
                "min_episodes": 200,
                "promote_abs_err": 0.15,
                "exam_terrains": ("flat",),
                "cooldown_steps": 480,
                "max_abs_err_up": 0.35,
                "max_abs_err_down": 0.50,
            },
        ),
    }
    return cfg
