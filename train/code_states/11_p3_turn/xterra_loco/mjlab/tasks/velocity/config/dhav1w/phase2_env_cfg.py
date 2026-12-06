"""dhav1w ``phase2`` env: phase1-highspeed + velocity estimator + reworked curricula.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2`` with the
estimator runner cfg (``rl_cfg.dhav1w_phase2_ppo_runner_cfg``). Builds on
:func:`.phase1_highspeed_env_cfg.dhav1w_phase1_highspeed_env_cfg` and changes:

1. Speed: the forward cap is gated on tracking AT the cap (true sim velocity)
   and falls there (``speed_from_tracking``), 0.5 -> 4.0 m/s in 0.1 m/s steps;
   reverse capped at 1.0 m/s. The terrain-coupled cap could not reach its
   x_max: mjlab sends envs that pass the top level back to a random level, so
   the fleet's mean level never nears the top.
2. Terrain promotion compares the actual net displacement against the one the
   command stream asked for (``terrain_levels_tracking``) instead of a fixed
   half-tile distance, which with short random-direction segments measured
   command luck rather than skill.
3. Episodes 30 s (training); twist resampled every 4.5 s; pose stays 10 s.
4. 70 deg pitch/roll terminates, matching the hardware safety cutoff.
5. Tracking kernels and the progress cap scaled to the 4.0 m/s ceiling; a 10%
   probe lane commands just above the cap (never certifies).
6. Obs group ``estimator_target`` (true body-frame linear velocity) labels the
   actor's velocity estimator. It is training-only: neither the actor nor the
   critic reads it, and the actor's deploy input layout (360-d, 6 frames,
   term-major) is unchanged.

Fixes after run p2_run1 (iter 1000: forward 5% error deterministic, but yaw
and lateral never moved, pose commands ignored, speed gate stuck at 0.5):

7. Yaw: wider exp kernel (std 0.25-0.5) + a linear term. The 0.1-0.25 kernel
   paid ~exp(-16) to a non-turning policy at 1 rad/s: no gradient.
8. Lateral (+-0.5 m/s, the PS asks for low-speed lateral): wider kernel,
   linear term doubled, and wheel-lift penalty relaxed 90% under a lateral
   command -- fixed-axis wheels cannot roll sideways, so lateral needs steps.
9. Pose command pinned to nominal (the RC only sends velocity, so deploy is
   always nominal); the obs term stays, so the actor input is unchanged, and
   base_height now enforces the calibrated stance.
10. The 2 m drop column (92% of its envs stuck at level 0, no cliffs in the PS)
    is replaced by discrete obstacles 2-10 cm, the PS's obstacle envelope.
11. Speed gate scores only after 1 s of settling per command segment, and
    passes at < 20% error (was 15%), demotes at > 40% (was 35%).

Fixes after p2_run3 (iter 600: cap 0.5 -> 0.9 -> 0.7, terrain mean 2.8, but
falls rising, base_height penalty -0.003 -> -0.53/s, still no yaw/lateral):

12. base_height and the pose metric measured ABSOLUTE z; on raised terrain
    that charged the ground's elevation. Both now read the base terrain scan.
13. Yaw/lateral: exp std fixed 0.5, linear terms at weight 1.0, a 15%
    pure-turn / pure-sidestep command lane, heading envs 0.5 -> 0.3.
14. Speed exam on the flat column only; terrain promotion at 90% of the
    commanded displacement (was 80%) so difficulty tracks skill.
15. DR eased toward the test: pushes every 5-10 s (was 1-3 s), wheel
    friction floor 0.25 (was 0.04).
"""

import math
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import GridPatternCfg, ObjRef, TerrainHeightSensorCfg
from mjlab.terrains import HfDiscreteObstaclesTerrainCfg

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


def dhav1w_phase2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)

    # ---- velocity-estimator label (training-only) ----
    cfg.observations["estimator_target"] = ObservationGroupCfg(
        terms={
            "base_lin_vel": ObservationTermCfg(
                func=envs_mdp.builtin_sensor,
                params={"sensor_name": "robot/imu_lin_vel"},
                clip=(-100.0, 100.0),
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )

    # ---- 70 deg fall termination (phase1 popped mjlab's fell_over) ----
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=envs_mdp.bad_orientation,
        params={"limit_angle": math.radians(_FALL_ANGLE_DEG)},
    )

    # ---- tracking kernels / progress cap sized for the 4.0 m/s ceiling ----
    # std_max = k * x_max keeps the kernel proportional at the top of the box
    # (see phase1_highspeed_env_cfg); avg-xy keeps phase1-highspeed's ratio.
    for _term, _std_max in (("track_lin_vel_x", _TRACK_K * _X_MAX),
                            ("track_avg_lin_vel_xy", 0.27 * _X_MAX)):
        _r = cfg.rewards.get(_term)
        if _r is not None:
            _r.params = {**_r.params, "std_max": _std_max}
    _prog = cfg.rewards.get("directional_progress")
    if _prog is not None:
        _prog.params = {**_prog.params, "max_progress_rate": _X_MAX}

    # ---- yaw + lateral: give them a gradient ----
    # Fixed std 0.5 (a non-turning robot at 1 rad/s still gets exp(-4), not
    # exp(-16)) and linear terms at weight 1.0 with support = the axis range,
    # so yaw/lateral pull as hard as forward x does.
    for _term in ("track_ang_vel_z", "track_lin_vel_y"):
        cfg.rewards[_term].params = {
            **cfg.rewards[_term].params, "std_min": 0.5, "std_max": 0.5,
        }
    cfg.rewards["track_ang_vel_z_lin"] = RewardTermCfg(
        func=xr.track_ang_vel_z_lin,
        weight=1.0,
        params={"command_name": "twist", "scale": 1.5},
    )
    cfg.rewards["track_lin_vel_y_lin"].weight = 1.0
    cfg.rewards["track_lin_vel_y_lin"].params = {
        **cfg.rewards["track_lin_vel_y_lin"].params, "scale": 1.0,
    }
    # Lateral needs stepping: relax the wheel-lift penalty fully (90%) from
    # |vy| = 0.4 m/s instead of half from 0.7.
    cfg.rewards["wheel_air_dwell"].params = {
        **cfg.rewards["wheel_air_dwell"].params, "relax_max": 0.9, "vy_ref": 0.4,
    }

    # ---- stance height measured against the TERRAIN, not world z ----
    # With no sensor, base_height (weight -5) and the pose metric used
    # absolute z: on raised slopes, bumps and pits it charged the robot for
    # the ground's elevation and grew to -0.53/s as terrain levels rose.
    # ``terrain_scan`` is a plain ray caster (no ``heights``); add a small
    # TerrainHeightSensor under the base: 0.4 x 0.2 m yaw-aligned grid, mean
    # clearance. Rays start 2 m up so a base inside a pit still sees ground.
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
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
    )
    cfg.rewards["base_height"].params = {
        **cfg.rewards["base_height"].params,
        "height_sensor_name": "base_clearance",
        "max_error": 0.3,
    }

    # ---- pose pinned to nominal (obs term kept: actor input unchanged) ----
    pose = cfg.commands["base_pose"]
    assert isinstance(pose, UniformBasePoseCommandCfg)
    pose.height_sensor_name = "base_clearance"
    pose.ranges.height = (0.0, 0.0)
    pose.ranges.pitch = (0.0, 0.0)
    pose.ranges.roll = (0.0, 0.0)
    pose.rel_default_envs = 1.0

    # ---- terrain: 2 m cliffs -> 2-10 cm obstacles (same column slot) ----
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
        # Pinned y/yaw of 0 would crash viser's sliders -- native viewer only.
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

    cfg.episode_length_s = _EPISODE_LENGTH_S

    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.resampling_time_range = (_TWIST_RESAMPLE_S, _TWIST_RESAMPLE_S)
    twist.ranges.lin_vel_x = (-_X_MIN, _X_MIN)  # starting box; owned by speed_levels
    # Probe lane: commands up to min(1.2*cap, cap+0.5) on one axis, so the
    # policy sees speeds just past the cap before it is examined on them.
    twist.rel_probe_envs = 0.10
    twist.ranges.lin_vel_y = (-_Y_MAX, _Y_MAX)
    twist.band_settle_s = _SETTLE_S
    # Pure-turn / pure-sidestep segments; fewer heading envs so more envs
    # carry a direct yaw-rate command (the RC sends yaw rate, not heading).
    twist.rel_axis_only_envs = 0.15
    twist.rel_heading_envs = 0.3

    # ---- domain randomization closer to the test (README: too much DR
    # hedges and runs slow). Push: one 250 N x 0.1 s shove in the PS, not a
    # +-0.6 m/s kick every 1-3 s. Friction: a field is ~0.5-1.0, not ice.
    cfg.events["push_robot"].interval_range_s = (5.0, 10.0)
    cfg.events["foot_friction"].params["ranges"] = (0.25, 1.5)

    cfg.curriculum = {
        "terrain_levels": CurriculumTermCfg(
            func=terrain_levels_tracking,
            params={
                "command_name": "twist",
                "promote_ratio": 0.9,
                "demote_ratio": 0.4,
                "min_expected_m": 4.0,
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
                # Judged on the FLAT column only, >= 200 episodes and
                # 50k at-cap steps per window; a 0.15 m/s mean error also
                # passes (wheel exploration noise is ~constant in m/s).
                "max_fall_frac_up": 0.08,
                "min_fall_frac_down": 0.20,
                "min_count": 50000,
                "min_episodes": 200,
                "promote_abs_err": 0.15,
                "exam_terrains": ("flat",),
                "cooldown_steps": 480,
            },
        ),
    }
    return cfg
