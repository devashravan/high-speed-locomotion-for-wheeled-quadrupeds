"""SprintTrotExam with the settled speed exam, rear calves kept off their end
stop, a symmetric and wider stance, a stricter yaw-rate barrier on rough
terrain at speed, and the lag right after a command change charged.

Resumes from SprintTrotExam model_21999 (not SprintTrotSteady: its
``leg_power_low_speed`` and ``speed_gap_closing`` cost speed and the block
course and are not carried over). Evidence, sim2sim on CPU (model_19000 /
model_21999), see ``analysis/sprinttrotbarrier_19000_baseline.md``:

1. Exam. The mean policy's at-cap error in the training env (cap 4.9) is
   1.04 m/s in the first second after a command change and 0.37 from 4 s on;
   ``band_settle_s`` 1 s scored mostly the catch-up and the cap sat at 4.9.
   Settled (2 s), unpushed exam with the acceleration floor, as in
   SprintTrotSteady (bars ``max(0.35, 0.08 cap)`` up, ``max(0.5, 0.14 cap)``
   down; a raise also needs the step-response acceleration to hold 75 % of
   its reference).
2. ``calf_limit_overrun`` (-10): rear calves past full extension (-0.86 rad)
   by up to 0.077 rad, 18-21 % of the time from 4.75 m/s; the real joint hits
   its end stop there. Charged from 0.05 rad inside the hard limit.
3. Stance. Wheel track 19-25 cm at 3-6 m/s against 39.5 cm in the default
   stance, and lopsided: left hips 0.08 (front) / 0.13 rad (rear) further in.
   ``hip_symmetry_avg`` (-1.0) charges the 1 s mean left/right mismatch
   (``stance_symmetry`` fades out at speed because a trot is asymmetric per
   step); ``stance_width`` charges from 0.17 m (34 cm track) instead of 0.15.
4. Yaw on rough terrain. On 10 cm bumps / steps at 5 m/s the robot keeps
   |v_y| at 0.03-0.07 m/s but its heading wanders 10-22 deg (yaw-rate RMS
   0.21 rad/s vs 0.16 on the flat dash). A blind actor sees 0.12 s of IMU
   history and cannot observe its heading, so the term it can act on is the
   yaw rate: ``track_ang_vel_z_barrier`` x2 on every non-flat column and
   x(1 + |cmd_x| / 3), i.e. x5 at 4.5 m/s on rough ground.
5. ``track_lin_vel_x_transient`` (-0.5): |cmd_x - v_x| for 2 s after each
   resample (and from a standing start). 3->5 m/s took 1.68 s at 21999 and
   0.92 s at 19000, so faster is reachable on this robot.

Left as they are, checked: wheel action std stays capped at 0.25 (rl cfg);
the gait at 4-5.5 m/s is a diagonal flying trot (94-96 % of two-wheel phases
diagonal), not a gallop, and its ~30 % flight is forced by the wheel speed
limit (a grounded wheel cannot roll faster than ~3.9 m/s), so ``flight_penalty``
and the lift terms stay; stance wheels already push past the rolling limit
(37 N at 5 m/s, ``stance_wheel_headroom``); episode continuation continued
1.5 % of episodes, left unchanged so it does not confound this stage.

Only env terms change (no observation, action or network change), so a
SprintTrotExam checkpoint resumes onto it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_exam_env_cfg import dhav1w_sprint_trot_exam_env_cfg
from .sprint_trot_steady_env_cfg import (
    BAND_PUSH_SKIP_S,
    BAND_SETTLE_S,
    EXAM_ABS_ERR_DOWN,
    EXAM_ABS_ERR_DOWN_FRAC,
    EXAM_ABS_ERR_UP,
    EXAM_ABS_ERR_UP_FRAC,
    MIN_ACCEL_FRAC,
    RISE_MIN_GAP,
)

CALF_OVERRUN_WEIGHT, CALF_OVERRUN_MARGIN = -10.0, 0.05  # [rad] inside the hard limit
HIP_SYMMETRY_WEIGHT = -1.0
HIP_SYMMETRY_TAU_S, HIP_SYMMETRY_DEAD_ZONE = 1.0, 0.02  # [s], [rad]
HIP_JOINTS = ("FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint")  # pairs: FL+FR, RL+RR
STANCE_MIN_HALF_WIDTH = 0.17  # [m] default stance 0.1975
ROUGH_YAW_GAIN = 2.0
ROUGH_TERRAINS = ("random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv", "obstacles", "stairs")
YAW_BARRIER_SPEED_GAIN, YAW_BARRIER_SPEED_REF = 1.0, 3.0
TRANSIENT_WEIGHT, TRANSIENT_WINDOW_S = -0.5, 2.0


def dhav1w_sprint_trot_stable_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotExam + settled exam, calf end-stop margin, symmetric wider
    stance, terrain/speed-scaled yaw barrier, transient forward tracking."""
    cfg = dhav1w_sprint_trot_exam_env_cfg(play=play)

    twist = cfg.commands["twist"]
    twist.band_settle_s = BAND_SETTLE_S
    twist.band_push_skip_s = BAND_PUSH_SKIP_S
    twist.rise_min_gap = RISE_MIN_GAP
    if "speed_levels" in cfg.curriculum:  # play configs drop the curricula
        cfg.curriculum["speed_levels"].params.update(
            max_abs_err_up=EXAM_ABS_ERR_UP, max_abs_err_up_frac=EXAM_ABS_ERR_UP_FRAC,
            max_abs_err_down=EXAM_ABS_ERR_DOWN, max_abs_err_down_frac=EXAM_ABS_ERR_DOWN_FRAC,
            min_accel_frac=MIN_ACCEL_FRAC,
        )

    # asset_cfg passed explicitly: the manager resolves only SceneEntityCfgs in
    # ``params``; a function default keeps joint_ids = all joints.
    R = cfg.rewards
    R["calf_limit_overrun"] = RewardTermCfg(
        func=xr.joint_limit_overrun, weight=CALF_OVERRUN_WEIGHT,
        params={"margin": CALF_OVERRUN_MARGIN,
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",))},
    )
    R["hip_symmetry_avg"] = RewardTermCfg(
        func=xr.hip_symmetry_avg, weight=HIP_SYMMETRY_WEIGHT,
        params={"command_name": "twist", "tau_s": HIP_SYMMETRY_TAU_S, "dead_zone": HIP_SYMMETRY_DEAD_ZONE,
                "asset_cfg": SceneEntityCfg("robot", joint_names=HIP_JOINTS, preserve_order=True)},
    )
    R["stance_width"].params["min_half_width"] = STANCE_MIN_HALF_WIDTH

    yaw = R["track_ang_vel_z_barrier"]
    names = (
        tuple(cfg.scene.terrain.terrain_generator.sub_terrains)
        if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None else ()
    )
    yaw.params = {
        "_inner": f"{xr.track_vel_barrier.__module__}.{xr.track_vel_barrier.__name__}",
        "_gains": {n: ROUGH_YAW_GAIN for n in ROUGH_TERRAINS if n in names},
        **yaw.params,
        "speed_gain": YAW_BARRIER_SPEED_GAIN, "speed_ref": YAW_BARRIER_SPEED_REF,
    }
    yaw.func = xr.terrain_scaled

    R["track_lin_vel_x_transient"] = RewardTermCfg(
        func=xr.track_lin_vel_x_transient, weight=TRANSIENT_WEIGHT,
        params={"command_name": "twist", "window_s": TRANSIENT_WINDOW_S},
    )
    return cfg
