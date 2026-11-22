"""Register the xTerra DHAV-1W (wheeled) high-speed velocity task.

Registers ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: phase1's
obs/action/reward contract on the high-speed terrain (25 deg slope columns,
uneven ramping to 0.10 m, a 0.20-share 2 m drop). The speed curriculum ramps x
from 0.5 to 1.0 m/s -- a starting baseline, not a ceiling. Pure ROLLING tops out
at WHEEL_MAX_SPEED 40 rad/s x 0.086 m = 3.44 m/s, but that bounds the wheels
rather than the robot, which can also propel itself with its legs; see the
headroom note in ``phase1_highspeed_env_cfg.py``.

Training is stock PPO on a plain MLP actor-critic (``rl/runner.py``); the runner
subclass only asserts the interleaved deploy contract at startup (see
``rl_cfg.py``).
"""

from mjlab.tasks.registry import register_mjlab_task

from .highspeed_run_env_cfg import (
    dhav1w_highspeed_run_bound_env_cfg,
    dhav1w_highspeed_run_trot_env_cfg,
)
from .highspeed_run_rl_cfg import (
    dhav1w_highspeed_run_bound_ppo_runner_cfg,
    dhav1w_highspeed_run_trot_ppo_runner_cfg,
)
from .highspeed_stride2_env_cfg import dhav1w_highspeed_stride2_env_cfg
from .highspeed_stride2_rl_cfg import dhav1w_highspeed_stride2_ppo_runner_cfg
from .highspeed_stride3_cat_env_cfg import dhav1w_highspeed_stride3_cat_env_cfg
from .highspeed_stride3_cat_rl_cfg import dhav1w_highspeed_stride3_cat_ppo_runner_cfg
from .highspeed_stride3_env_cfg import dhav1w_highspeed_stride3_env_cfg
from .highspeed_stride3_gait_env_cfg import dhav1w_highspeed_stride3_gait_env_cfg
from .highspeed_stride3_gait_rl_cfg import (
    dhav1w_highspeed_stride3_gait_mirror_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_ppo_runner_cfg,
)
from .highspeed_stride3_gait_eval_env_cfg import dhav1w_highspeed_stride3_gait_eval_env_cfg
from .highspeed_stride3_gait_sprint_env_cfg import dhav1w_highspeed_stride3_gait_sprint_env_cfg
from .highspeed_stride3_gait_sprint2_env_cfg import dhav1w_highspeed_stride3_gait_sprint2_env_cfg
from .highspeed_stride3_gait_sprint2_rl_cfg import dhav1w_highspeed_stride3_gait_sprint2_ppo_runner_cfg
from .highspeed_stride3_gait_sprint3_env_cfg import dhav1w_highspeed_stride3_gait_sprint3_env_cfg
from .highspeed_stride3_gait_sprint3_rl_cfg import dhav1w_highspeed_stride3_gait_sprint3_ppo_runner_cfg
from .highspeed_stride3_gait_sprint4_env_cfg import dhav1w_highspeed_stride3_gait_sprint4_env_cfg
from .highspeed_stride3_gait_sprint4_rl_cfg import dhav1w_highspeed_stride3_gait_sprint4_ppo_runner_cfg
from .highspeed_stride3_gait_sprint5_env_cfg import dhav1w_highspeed_stride3_gait_sprint5_env_cfg
from .highspeed_stride3_gait_sprint5_rl_cfg import dhav1w_highspeed_stride3_gait_sprint5_ppo_runner_cfg
from .highspeed_stride3_gait_sprint6_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint6_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint6_nostance_env_cfg,
)
from .highspeed_stride3_gait_sprint6_rl_cfg import (
    dhav1w_highspeed_stride3_gait_sprint6_nostance_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint6_ppo_runner_cfg,
)
from .highspeed_stride3_gait_sprint7_env_cfg import dhav1w_highspeed_stride3_gait_sprint7_env_cfg
from .highspeed_stride3_gait_sprint7_rl_cfg import dhav1w_highspeed_stride3_gait_sprint7_ppo_runner_cfg
from .highspeed_stride3_gait_sprint8_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint8_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint8_hist12_env_cfg,
)
from .highspeed_stride3_gait_sprint8_rl_cfg import (
    dhav1w_highspeed_stride3_gait_sprint8_hist12_polish_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint8_hist12_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint8_polish_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint8_ppo_runner_cfg,
)
from .highspeed_stride3_gait_sprint10_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_gap_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_spread_env_cfg,
)
from .highspeed_stride3_gait_sprint10_rl_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_gap_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_spread_ppo_runner_cfg,
)
from .highspeed_stride3_gait_sprint10_speed_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_speed2_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speed_env_cfg,
)
from .highspeed_stride3_gait_sprint10_speed3_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speed3b_env_cfg,
)
from .highspeed_stride3_gait_sprint10_speed4_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_speed4_env_cfg
from .highspeed_stride3_gait_sprint10_speed5_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_speed5_env_cfg
from .highspeed_stride3_gait_sprint10_speed6_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg
from .highspeed_stride3_gait_sprint10_robust_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_robust_env_cfg
from .highspeed_stride3_gait_sprint10_speed_rl_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_speed2_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speed3_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speed3b_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speed4_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speed5_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speed6_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speed_ppo_runner_cfg,
)
from .highspeed_stride3_gait_sprint9_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint9_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint9_hist16_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint9_tall_env_cfg,
)
from .highspeed_stride3_gait_sprint9_rl_cfg import (
    dhav1w_highspeed_stride3_gait_sprint9_hist16_polish_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint9_hist16_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint9_polish_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint9_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint9_tall_ppo_runner_cfg,
)
from .highspeed_stride3_gait_sprint_rl_cfg import dhav1w_highspeed_stride3_gait_sprint_ppo_runner_cfg
from .highspeed_stride3_gait_eval_rl_cfg import dhav1w_highspeed_stride3_gait_eval_ppo_runner_cfg
from .highspeed_stride3_hist_env_cfg import dhav1w_highspeed_stride3_hist_env_cfg
from .highspeed_stride3_hist_rl_cfg import dhav1w_highspeed_stride3_hist_ppo_runner_cfg
from .highspeed_stride3_rl_cfg import (
    dhav1w_highspeed_stride3_nomirror_ppo_runner_cfg,
    dhav1w_highspeed_stride3_ppo_runner_cfg,
)
from .highspeed_stride_env_cfg import (
    dhav1w_highspeed_stride_env_cfg,
    dhav1w_highspeed_stride_warm_env_cfg,
)
from .highspeed_stride_rl_cfg import (
    dhav1w_highspeed_stride_ppo_runner_cfg,
    dhav1w_highspeed_stride_warm_ppo_runner_cfg,
)
from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
)
from .vpies_env_cfg import dhav1w_vpies_env_cfg
from .vpies_rl_cfg import Dhav1wVpiesRunner, dhav1w_vpies_ppo_runner_cfg
from .velocity_estimator_env_cfg import dhav1w_velocity_estimator_env_cfg
from .velocity_estimator_rl_cfg import (
    Dhav1wVelocityEstimatorRunner,
    dhav1w_velocity_estimator_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# VPIES without scaffold (vpies_env_cfg.py, vpies_rl_cfg.py): the same env,
# rewards and curriculum as Phase1, with 50-frame actor history, a dual
# short/long history encoder and a velocity estimator in front of the MLP head.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedVpies-Dhav1w-Phase1",
    env_cfg=dhav1w_vpies_env_cfg(),
    play_env_cfg=dhav1w_vpies_env_cfg(play=True),
    rl_cfg=dhav1w_vpies_ppo_runner_cfg(),
    runner_cls=Dhav1wVpiesRunner,
)

# Velocity estimator (velocity_estimator_env_cfg.py, velocity_estimator_rl_cfg.py):
# the same env, rewards and curriculum as Phase1, plus the estimator_target
# label group; a concurrent body-velocity estimator feeds the actor MLP.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedVelocityEstimator-Dhav1w-Phase1",
    env_cfg=dhav1w_velocity_estimator_env_cfg(),
    play_env_cfg=dhav1w_velocity_estimator_env_cfg(play=True),
    rl_cfg=dhav1w_velocity_estimator_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# High-speed running (highspeed_run_env_cfg.py, highspeed_run_rl_cfg.py): the
# ``new`` env + soumil_old's Stage 5 (speed) + the Hound recipe, velocity-
# estimator actor, trained from scratch. Two gait variants.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedRunTrot-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_run_trot_env_cfg(),
    play_env_cfg=dhav1w_highspeed_run_trot_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_run_trot_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedRunBound-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_run_bound_env_cfg(),
    play_env_cfg=dhav1w_highspeed_run_bound_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_run_bound_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# High-speed stride (highspeed_stride_env_cfg.py, highspeed_stride_rl_cfg.py):
# the trot ``highspeed_run`` env + a stroke gait inside the motors' operating
# region (Hound MOR), aimed at 5+ m/s. ``...Stride`` trains from scratch;
# ``...StrideWarm`` starts its speed cap at 3.0 m/s for ``--warm_start`` from a
# ``highspeed_run`` checkpoint (same network).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStrideWarm-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride_warm_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride_warm_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride_warm_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# High-speed stride 2 (highspeed_stride2_env_cfg.py, highspeed_stride2_rl_cfg.py):
# ``highspeed_stride`` + a fall-tolerant speed exam above 3.4 m/s, softer pushes
# while running and more stride pay. ``--warm_start`` from a
# ``highspeed_stride_warm`` checkpoint; speed cap starts at 4.5 m/s.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride2-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride2_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride2_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride2_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# High-speed stride 3 (highspeed_stride3_env_cfg.py, highspeed_stride3_rl_cfg.py):
# ``highspeed_stride2`` + robustness at ~5 m/s: yaw at speed inside a lateral-
# acceleration envelope, low-pass roll, touchdown rim match, calf reserve,
# hardware margins, representative-robot speed exam, full running pushes, tilt
# margin, launch. ``...Stride3`` adds the staged left/right symmetry PPO;
# ``...Stride3NoMirror`` is the same env without it. ``--warm_start`` from a
# ``highspeed_stride2`` checkpoint; speed cap starts at 5.0 m/s.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3NoMirror-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_nomirror_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# Phase B (highspeed_stride3_hist_*): ``highspeed_stride3`` + 16-frame actor
# history (ARCHITECTURE CHANGE: extend a stride3 checkpoint with
# scripts/mjlab/extend_history.py, then --warm_start) + grass-like ground and
# motor-strength randomisation + more rough ground.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3Hist-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_hist_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_hist_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_hist_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# Phase C (highspeed_stride3_cat_*): ``highspeed_stride3_hist`` + Constraints as
# Terminations (motor region, calf speed and stop, tilt, hip tuck).
# --warm_start from a ``highspeed_stride3_hist`` checkpoint.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3CaT-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_cat_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_cat_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_cat_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# highspeed_stride3_gait_*: ``highspeed_stride3`` + Soumil's reward-audit method
# applied to the skim: positive swing clearance, clearance-gated stroke and
# trot, running energy bonus, tighter calf stop and hip tuck; entropy 0.003.
# ``...GaitMirror`` uses the mirror-equivariant actor (Soumil Stage 4);
# ``...Gait`` keeps the stride3 mirror augmentation (ablation). --warm_start
# from a ``highspeed_stride3`` checkpoint (e.g. model_1500).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitMirror-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_mirror_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3Gait-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# highspeed_stride3_gait_eval_*: the gait-mirror task on xTerra's evaluator wheel
# contact (condim 6, rolling 0.01 m) + ground / motor DR, CaT on calf stop, hip
# tuck, tilt and motor region, sharper and larger forward tracking at speed,
# wider yaw envelope, lr 1e-4. --warm_start from gait mirror model_1999.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitEval-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_eval_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_eval_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_eval_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# highspeed_stride3_gait_sprint_*: the gait-mirror task on the evaluator's wheels +
# Soumil's Sprint re-weighting (gate 3.0 -> 3.5, touchdown prices capped, linear
# sprint pay, wheel_brake) + a step-start lane and calf / hip / tilt CaT (p_max
# 0.02) against the gait_eval stall band. --warm_start from gait mirror model_1999.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# highspeed_stride3_gait_sprint2_*: gait_sprint + command precision (progress cap
# 1.0x, overspeed and lateral-slip penalties, std cap 0.35, entropy 0.001), no
# CaT, a 25 % step-start lane (2-3.5 and 3.5-6 m/s), motor-strength and ground
# randomisation, dashes over the 10 cm obstacle column.
# --warm_start from gait_sprint model_700.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint2-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint2_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint2_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint2_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# highspeed_stride3_gait_sprint3_*: gait_sprint2 + std unfreeze on load, an eval-dash
# lane with its training metric (Metrics/twist/evaldash_v_sum / evaldash_cnt),
# wheel_brake x3, speed ceiling 6.0 -> 6.5, energy_eff_run 0.25 -> 1.5 (scale
# 0.8 -> 0.5). --warm_start from gait_sprint2 model_1400.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint3-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint3_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint3_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint3_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# highspeed_stride3_gait_sprint4_*: gait_sprint3 with the 6.0 m/s reward ceiling
# lifted (sprint_speed v_ceiling, exam, dashes to 7.5), stroke cap 4.5, wheel_brake
# -1e-2, a stride-period penalty above 4.2 Hz (phase A); then, ramped in over
# iterations 800-1200, adaptive calf-stop / leg-saturation weights, leg smoothness
# at speed and wider ground / motor randomisation (phase B).
# --warm_start from gait_sprint3 model_1500.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint4-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint4_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint4_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint4_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# highspeed_stride3_gait_sprint5_*: gait_sprint4 made hardware-safe (wheel clearance,
# training-only calf stop -0.94, train with --max_delay 6) with one clean gait
# 4-7 m/s (trot x2.5, landing bounce, body motion, leg load balance, stride
# regularity), the calibrated stance at rest (stand_pose, stop lane) and yaw at
# speed (envelope 3.5 m/s^2, yaw tracking at speed, no outward lean); all ramped
# in over iterations 0-300. --warm_start from gait_sprint4 model_300.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint5-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint5_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint5_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint5_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# highspeed_stride3_gait_sprint6_*: gait_sprint5 with the real calf stop back,
# CaT (calf stop, hip tuck, tilt, wheel gap 30 ms ahead), calf target penalty,
# HOUND's diagonal-pair gait reward + diagonal mismatch, a speed-scheduled
# stance (120 ms at 4 m/s -> 45 ms at 7), HOUND base motion and soft touchdown,
# a 4-7 m/s cruise lane, stronger overspeed and yaw at speed; new terms ramp in
# over iterations 0-300. --warm_start from sprint5 model_1900 (A, B) or sprint4
# model_300 (C = A from that donor); train with --max_delay 6.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint6-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint6_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint6_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint6_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# Variant B: sprint6 without the speed-scheduled stance target.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint6NoStance-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint6_nostance_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint6_nostance_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint6_nostance_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# highspeed_stride3_gait_sprint7_*: gait_sprint6 + the hardest terrain at a full
# stick (stairs to 17 cm, obstacles to 20 cm, slopes to 0.50; hard columns dash at
# 4.5-7 m/s while the rewards read ``twist_target``, the stick clipped to a
# per-column speed cap moved by a grid curriculum), terrain mix and spawn rows,
# heading hold on slopes, a touchdown-synchrony trot reward and more speed pay.
# --warm_start from sprint6 model_1999; train with --max_delay 6.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint7-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint7_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint7_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint7_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# highspeed_stride3_gait_sprint8_*: gait_sprint6 with speed paid as tracking
# inside a 6.6 m/s envelope, a per-second trot reward, stability kept at speed,
# a faster launch, a fall penalty and a 55 deg tilt cut (project doc
# sprint8-plan.md). Variant A (6-frame actor): --warm_start from sprint6
# model_1999. Variant B (12-frame actor, ARCHITECTURE CHANGE): --warm_start
# from that checkpoint extended with scripts/mjlab/extend_history.py --to 12.
# Explore stage first, then the Polish task from the best explore checkpoint.
# Train with --max_delay 8.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint8-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint8_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint8_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint8_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint8Polish-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint8_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint8_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint8_polish_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint8Hist12-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint8_hist12_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint8_hist12_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint8_hist12_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint8Hist12Polish-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint8_hist12_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint8_hist12_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint8_hist12_polish_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# highspeed_stride3_gait_sprint9_*: sprint8 B trained for xTerra's hidden check
# at its worst (whole-robot COM payload, full pushes at speed, 0-40 ms latency
# on every group, self-contact termination, full stick on rough ground with
# reward-side speed caps, motor characterisation DR) and an envelope that
# follows the robot up to 9 m/s (doc.md section 34, project doc
# sprint9-8ms-plan.md). Sprint9 (12 frames): --warm_start sprint8 B model_1200.
# Sprint9Hist16: extend that checkpoint with extend_history.py --to 16 first.
# Sprint9Tall: taller default pose; shift the donor with shift_default_pose.py.
# Latency is in the env cfg: no --max_delay needed.
for _tid, _env, _rl in (
    ("Sprint9", dhav1w_highspeed_stride3_gait_sprint9_env_cfg, dhav1w_highspeed_stride3_gait_sprint9_ppo_runner_cfg),
    ("Sprint9Polish", dhav1w_highspeed_stride3_gait_sprint9_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint9_polish_ppo_runner_cfg),
    ("Sprint9Hist16", dhav1w_highspeed_stride3_gait_sprint9_hist16_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint9_hist16_ppo_runner_cfg),
    ("Sprint9Hist16Polish", dhav1w_highspeed_stride3_gait_sprint9_hist16_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint9_hist16_polish_ppo_runner_cfg),
    ("Sprint9Tall", dhav1w_highspeed_stride3_gait_sprint9_tall_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint9_tall_ppo_runner_cfg),
):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeedStride3Gait{_tid}-Dhav1w-Phase3",
        env_cfg=_env(),
        play_env_cfg=_env(play=True),
        rl_cfg=_rl(),
        runner_cls=Dhav1wVelocityEstimatorRunner,
    )

# highspeed_stride3_gait_sprint10_*: Sprint9 + heading against an off-centre
# payload, envelope measured on nominal robots (doc.md section 35). Warm start
# from the best Sprint9 checkpoint; Spread through shift_default_pose.py --to spread.
for _tid, _env, _rl in (
    ("Sprint10", dhav1w_highspeed_stride3_gait_sprint10_env_cfg, dhav1w_highspeed_stride3_gait_sprint10_ppo_runner_cfg),
    ("Sprint10Gap", dhav1w_highspeed_stride3_gait_sprint10_gap_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint10_gap_ppo_runner_cfg),
    ("Sprint10Spread", dhav1w_highspeed_stride3_gait_sprint10_spread_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint10_spread_ppo_runner_cfg),
):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeedStride3Gait{_tid}-Dhav1w-Phase3",
        env_cfg=_env(),
        play_env_cfg=_env(play=True),
        rl_cfg=_rl(),
        runner_cls=Dhav1wVelocityEstimatorRunner,
    )

# Speed probe (doc.md section 36): can the official-constant robot run 8+ m/s?
# Warm start Sprint9 model_2999; one run.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed2-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed2_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed2_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed2_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed3-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed3_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed3b-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed3b_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed3b_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed3b_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed4-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed4_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed4_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed4_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
# Speed5 (16 Nov, docs/doc.md sections 43-44): Speed3's world from Speed3 model_500
# with the wheel spin measured in the world (wheel_brake, touchdown_rim_match),
# a stance-leg-height reward (the speed lever), the ratio envelope at 0.84 and
# no slopes / stairs / airborne penalty.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed5-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed5_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed5_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed5_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
# Speed6 (16 Nov, docs/doc.md sections 45-47): Speed5 + the front stance (one-sided
# touchdown rim match, front landing at the hip, front-stance pitch), leg-height
# ramp 0.36-0.41, envelope from 8.0 at ratio 0.80. Warm start Speed5 model_1499.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed6-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed6_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
# Robust7.7 (16 Nov, docs/doc.md section 49): Speed6 + per-env lanes (speed /
# grass / payload / push / turn) whose randomisation hardens with their own
# fall share, per-lane reward-side speed caps, low-speed curb columns + stall
# penalty, and a frozen-teacher anchor on the speed lane's fast flat dash.
# Warm start Speed6 model_1000. NoAnchor: the same env with plain CaT PPO.
from .highspeed_stride3_gait_sprint10_robust_rl_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_robust_noanchor_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_robust_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10RobustNoAnchor-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust_noanchor_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# Structural speed probes (16 Nov, docs/doc.md section 50): Speed6's world and
# rewards with ONE change each, warm start Speed6 model_1000. Knee70: calf
# kp / kd 40 / 1 -> 70 / 2 (declared ablation, untested on hardware). Tall:
# Sprint9's TALL_POSE default (warm start from shift_default_pose.py --to tall).
from .highspeed_stride3_gait_sprint10_structure_env_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_speed6_knee70_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speed6_tall_env_cfg,
)
from .highspeed_stride3_gait_sprint10_structure_rl_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_speed6_knee70_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speed6_tall_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed6Knee70-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed6_knee70_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed6_knee70_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed6_knee70_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed6Tall-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed6_tall_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed6_tall_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_speed6_tall_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# Robust2 (17 Nov, docs/doc.md section 55): Robust7.7 with the lane gate relative
# to the speed lane (Robust7.7's lanes never left severity 0), rough ground to
# 10 cm by row, payload lane capped at the judge's 10 kg. Warm start Robust7.7
# model_1300.
from .highspeed_stride3_gait_sprint10_robust2_env_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_robust2_env_cfg,
)
from .highspeed_stride3_gait_sprint10_robust_rl_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_robust2_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust2-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust2_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust2_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust2_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# Robust3 (17 Nov, project doc claude/logic-audit-17nov.md): Robust2 + curb
# columns at the full stick inside the dashes (Deva's E step_10cm), line
# holding with no heading command (payload circling, judge item 10), gentler
# launch. Warm start Robust7.7 model_1300.
from .highspeed_stride3_gait_sprint10_robust3_env_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg,
)
from .highspeed_stride3_gait_sprint10_robust_rl_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_robust3_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust3-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust3_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# SpeedX (17 Nov, project doc claude/logic-audit-17nov.md): speed specialist on
# Speed6's world, speed-hostile rewards dropped, thigh kd 1.0 -> 0.5 (declared
# ablation). Kd1: rewards only. Tall: + Sprint9 TALL_POSE. Warm start Speed6
# model_1000 (Tall: shift_default_pose.py --to tall).
from .highspeed_stride3_gait_sprint10_speedx_env_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_speedx_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speedx_kd1_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speedx_tall_env_cfg,
)
from .highspeed_stride3_gait_sprint10_speedx_rl_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_speedx_kd1_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speedx_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_speedx_tall_ppo_runner_cfg,
)

for _suffix, _env_fn, _rl_fn in (
    ("SpeedX", dhav1w_highspeed_stride3_gait_sprint10_speedx_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint10_speedx_ppo_runner_cfg),
    ("SpeedXKd1", dhav1w_highspeed_stride3_gait_sprint10_speedx_kd1_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint10_speedx_kd1_ppo_runner_cfg),
    ("SpeedXTall", dhav1w_highspeed_stride3_gait_sprint10_speedx_tall_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint10_speedx_tall_ppo_runner_cfg),
):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10{_suffix}-Dhav1w-Phase3",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=_rl_fn(),
        runner_cls=Dhav1wVelocityEstimatorRunner,
    )

# Robust4 (17 Nov, project doc claude/robust3-speedx-results.md): Robust3 with
# the payload lane at full severity from the start, 50 % straight dashes and
# line_drift -2, against the payload circling in Deva's group C. Warm start
# Robust3 model_1499.
from .highspeed_stride3_gait_sprint10_robust4_env_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_robust4_env_cfg,
)
from .highspeed_stride3_gait_sprint10_robust_rl_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_robust4_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust4-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust4_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust4_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust4_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# Robust5 (18 Nov, repo docs/doc.md section 58, project doc
# claude/two-day-robust-plan.md): Robust3 + E (terrain at speed) / Y (yaw bias
# under load) / S (leg-to-leg contact termination). Warm start Robust3 model_1499.
from .highspeed_stride3_gait_sprint10_robust5_env_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_robust5e_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_robust5ey_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_robust5eys_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_robust5y_env_cfg,
)
from .highspeed_stride3_gait_sprint10_robust_rl_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_robust5e_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_robust5ey_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_robust5eys_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_robust5y_ppo_runner_cfg,
)

for _suffix, _env_fn, _rl_fn in (
    ("Robust5E", dhav1w_highspeed_stride3_gait_sprint10_robust5e_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint10_robust5e_ppo_runner_cfg),
    ("Robust5Y", dhav1w_highspeed_stride3_gait_sprint10_robust5y_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint10_robust5y_ppo_runner_cfg),
    ("Robust5EY", dhav1w_highspeed_stride3_gait_sprint10_robust5ey_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint10_robust5ey_ppo_runner_cfg),
    ("Robust5EYS", dhav1w_highspeed_stride3_gait_sprint10_robust5eys_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint10_robust5eys_ppo_runner_cfg),
):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10{_suffix}-Dhav1w-Phase3",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=_rl_fn(),
        runner_cls=Dhav1wVelocityEstimatorRunner,
    )

# HW (18 Nov, repo docs/review_18nov.md and docs/judge_discord.md): a
# hardware-safe gait on Robust5 EYS: flight penalty, trot reward, weaker
# training motors, any self-contact ends the episode, envelope to 7.5 m/s.
# Donor sprint8 B model_1200 or Robust3 model_1000; HwScratch from scratch.
from .highspeed_stride3_gait_sprint10_hw_env_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_hw_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_hw_scratch_env_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_hw_strong_env_cfg,
)
from .highspeed_stride3_gait_sprint10_robust_rl_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_hw_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_hw_scratch_ppo_runner_cfg,
    dhav1w_highspeed_stride3_gait_sprint10_hw_strong_ppo_runner_cfg,
)

for _suffix, _env_fn, _rl_fn in (
    ("Hw", dhav1w_highspeed_stride3_gait_sprint10_hw_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint10_hw_ppo_runner_cfg),
    ("HwStrong", dhav1w_highspeed_stride3_gait_sprint10_hw_strong_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint10_hw_strong_ppo_runner_cfg),
    ("HwScratch", dhav1w_highspeed_stride3_gait_sprint10_hw_scratch_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint10_hw_scratch_ppo_runner_cfg),
):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10{_suffix}-Dhav1w-Phase3",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=_rl_fn(),
        runner_cls=Dhav1wVelocityEstimatorRunner,
    )

# Estimator probe (20 Nov, repo docs/research_workflow.md): not a training
# task. scripts/mjlab/estimator_probe_record.py drives a donor's _jit.pt in
# its play env with a 0-10 kg whole-robot-COM payload and Robust3's terrain,
# and records a 50-frame actor history plus true payload, contacts, wheel
# heights and ground plane; scripts/mjlab/estimator_probe_fit.py scores which
# estimator heads the actor's inputs can support. The rl_cfg is the donor's
# (unused for recording).
from .estimator_probe_env_cfg import (  # noqa: E402
    dhav1w_estimator_probe_robust3_env_cfg,
    dhav1w_estimator_probe_sprint8_hist12_env_cfg,
)

for _suffix, _env_fn, _rl_fn in (
    ("EstimatorProbeRobust3", dhav1w_estimator_probe_robust3_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint10_robust3_ppo_runner_cfg),
    ("EstimatorProbeSprint8Hist12", dhav1w_estimator_probe_sprint8_hist12_env_cfg,
     dhav1w_highspeed_stride3_gait_sprint8_hist12_ppo_runner_cfg),
):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-{_suffix}-Dhav1w-Phase3",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=_rl_fn(),
        runner_cls=Dhav1wVelocityEstimatorRunner,
    )

# Robust3 + payload head (Run 1, 20 Nov, repo docs/doc.md section 60): Robust3's
# env with the payload label in the estimator target; the velocity estimator
# also predicts payload mass and whole-robot COM x / y (PayloadEstimatorMLPModel,
# ARCHITECTURE CHANGE: actor input 723 -> 726). Warm start Robust3 model_1000
# converted by scripts/mjlab/add_payload_head.py (identical policy at it 0).
from .highspeed_stride3_gait_sprint10_robust3_payload_head_env_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head_env_cfg,
)
from .highspeed_stride3_gait_sprint10_robust3_payload_head_rl_cfg import (  # noqa: E402
    dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust3PayloadHead-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
