"""SprintTrotExam with the speed exam on settled, unpushed tracking plus an
acceleration floor, 4-20 cm obstacles instead of stairs, longer pushes with a
push-recovery term, a speed-scaled yaw barrier, a gap-closing term and leg
power charged below the leg-propulsion speeds.

Why (SprintTrotExam run ``m3bestv2conts6_sprinttrotexamxml``, 19003-21999, and
model_19000 probed in this env and in sim2sim):

- The cap never rose: 5.1 -> 4.9 by 19219 and held there by the floor, 333
  exams, none passed. The mean policy (model_19000) in the training env at
  cap 5.0 misses the at-cap command by 0.62 m/s on average, but by 1.30 m/s
  in the first second after a command change, 0.53 in the next and 0.32-0.35
  from 2 s on. Wheel friction does not explain it (0.53-0.70 across bins).
  ``band_settle_s`` was 1.0, so the exam (bars 0.35 up / 0.5 down) mostly
  scored the catch-up.
- Course eval (model_19000): fell on 15-20 cm blocks at 5 m/s (training
  obstacles 2-10 cm); a 250 N push moved it 2.0 m sideways at 4 m/s for
  0.1 s and up to 4.8 m for 0.2 s (training pushes 0.1 s only); 100 m dash
  yaw-rate RMS 0.07 / 0.20 / 0.71 rad/s at 3 / 5 / 6 m/s.
- CoT: at the same speed 5 % above model_16200, all in thigh and calf work;
  legs already swing at 3 m/s (thigh+calf CoT 0.081 vs 0.019).

1. Exam: ``band_settle_s`` 1 -> 2 s; band steps within 1 s of a push are not
   scored; bars ``max(0.35, 0.08 cap)`` up and ``max(0.5, 0.14 cap)`` down
   (0.40 / 0.70 at 5 m/s); a raise also needs the exam envs' mean
   acceleration after a >= 1 m/s command step to stay above 75 % of its
   reference (first 3 windows), so settling-only grading cannot hide a
   slower response.
2. Terrain: ``stairs`` removed (not part of the task), its share given to
   ``obstacles``, whose heights now run 4 -> 20 cm with the row (was 2 -> 10).
3. Pushes 0.1 -> 0.1-0.2 s (force unchanged); ``push_recovery_lateral``
   (-0.5): ``(v_y - cmd_y)^2`` during a push and 1 s after.
4. ``track_ang_vel_z_barrier`` scaled by ``1 + |cmd_x| / 3``.
5. ``speed_gap_closing`` (+0.5): rate at which the forward gap to the
   current command shrinks; telescopes per segment, so it pays for closing
   sooner, not for oscillating.
6. ``leg_power_low_speed`` (-2.0): leg CoT, full below 3.2 m/s commanded,
   off above 4.2 (where trot and stance retraction are paid).

Only env terms change (no observation, action or network change), so a
SprintTrotExam or SprintTrotBarrier checkpoint resumes onto it. The terrain
layout changes, so the restored exam-env mask is rebuilt
(:func:`.curriculums.speed_from_tracking`).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_exam_env_cfg import dhav1w_sprint_trot_exam_env_cfg

BAND_SETTLE_S = 2.0
BAND_PUSH_SKIP_S = 1.0
RISE_MIN_GAP = 1.0  # [m/s] command steps timed for the acceleration check
EXAM_ABS_ERR_UP, EXAM_ABS_ERR_UP_FRAC = 0.35, 0.08
EXAM_ABS_ERR_DOWN, EXAM_ABS_ERR_DOWN_FRAC = 0.5, 0.14
MIN_ACCEL_FRAC = 0.75
OBSTACLE_HEIGHT_RANGE = (0.04, 0.20)  # [m] row 0 -> last row
PUSH_DURATION_S = (0.1, 0.2)
PUSH_RECOVERY_WEIGHT = -0.5
PUSH_RECOVERY_WINDOW_S = 1.0
YAW_BARRIER_SPEED_GAIN, YAW_BARRIER_SPEED_REF = 1.0, 3.0
GAP_CLOSING_WEIGHT = 0.5
LEG_POWER_WEIGHT = -2.0
LEG_POWER_V0, LEG_POWER_V1 = 3.2, 4.2


def _drop_stairs(cfg: ManagerBasedRlEnvCfg) -> None:
    """Remove the stairs column and every name-keyed setting that points at it."""
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is None or "stairs" not in gen.sub_terrains:
        return
    share = gen.sub_terrains.pop("stairs").proportion
    if "obstacles" in gen.sub_terrains:
        gen.sub_terrains["obstacles"].proportion += share
    twist = cfg.commands["twist"]
    twist.terrain_speed_caps = {k: v for k, v in twist.terrain_speed_caps.items() if k != "stairs"}
    twist.terrain_yaw_caps = {k: v for k, v in twist.terrain_yaw_caps.items() if k != "stairs"}
    twist.sprint_terrains = tuple(t for t in twist.sprint_terrains if t != "stairs")
    levels = cfg.curriculum.get("terrain_levels")
    if levels is not None and "promote_ratio_by_terrain" in levels.params:
        levels.params["promote_ratio_by_terrain"] = {
            k: v for k, v in levels.params["promote_ratio_by_terrain"].items() if k != "stairs"
        }


def dhav1w_sprint_trot_steady_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotExam + settled/unpushed exam with an acceleration floor, 4-20 cm
    obstacles (no stairs), 0.1-0.2 s pushes, push recovery, speed-scaled yaw
    barrier, gap closing, low-speed leg power."""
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

    _drop_stairs(cfg)
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None and "obstacles" in gen.sub_terrains:
        gen.sub_terrains["obstacles"].obstacle_height_range = OBSTACLE_HEIGHT_RANGE

    push = cfg.events.get("push_force")
    if push is not None:
        push.params = {**push.params, "duration_s": PUSH_DURATION_S}

    R = cfg.rewards
    R["push_recovery_lateral"] = RewardTermCfg(
        func=xr.push_recovery_lateral, weight=PUSH_RECOVERY_WEIGHT,
        params={"command_name": "twist", "event_name": "push_force", "window_s": PUSH_RECOVERY_WINDOW_S},
    )
    R["track_ang_vel_z_barrier"].params.update(
        speed_gain=YAW_BARRIER_SPEED_GAIN, speed_ref=YAW_BARRIER_SPEED_REF,
    )
    R["speed_gap_closing"] = RewardTermCfg(
        func=xr.speed_gap_closing, weight=GAP_CLOSING_WEIGHT, params={"command_name": "twist"},
    )
    R["leg_power_low_speed"] = RewardTermCfg(
        func=xr.leg_power_low_speed, weight=LEG_POWER_WEIGHT,
        params={"command_name": "twist", "v0": LEG_POWER_V0, "v1": LEG_POWER_V1},
    )
    return cfg
