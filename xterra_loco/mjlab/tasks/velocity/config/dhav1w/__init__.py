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
from .highspeed_stride_stability_env_cfg import dhav1w_highspeed_stride_stability_env_cfg
from .highspeed_stride_stability_rl_cfg import dhav1w_highspeed_stride_stability_ppo_runner_cfg
from .highspeed_stride_stability2_env_cfg import dhav1w_highspeed_stride_stability2_env_cfg
from .highspeed_stride_stability2_rl_cfg import dhav1w_highspeed_stride_stability2_ppo_runner_cfg
from .highspeed_stride_stability3_env_cfg import dhav1w_highspeed_stride_stability3_env_cfg
from .highspeed_stride_stability3_rl_cfg import dhav1w_highspeed_stride_stability3_ppo_runner_cfg
from .highspeed_stride_robust_env_cfg import dhav1w_highspeed_stride_robust_env_cfg
from .highspeed_stride_robust_rl_cfg import dhav1w_highspeed_stride_robust_ppo_runner_cfg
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

# High-speed stride stability, V2-Mid climbing (highspeed_stride_stability_env_cfg.py,
# highspeed_stride_stability_rl_cfg.py): ``highspeed_stride2`` + curb-ring / block
# columns (2-14 cm, commands capped at 3.0 m/s there), face-contact wheel lift,
# stalled body lift and a firmer hip penalty. The fleet speed cap starts at
# 6.0 m/s. ``--warm_start`` from a ``highspeed_stride2`` checkpoint.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStrideStability-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride_stability_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride_stability_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride_stability_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# High-speed stride stability 2 (highspeed_stride_stability2_env_cfg.py,
# highspeed_stride_stability2_rl_cfg.py): ``highspeed_stride_stability`` with the
# face-contact wheel-lift stall bar scaled to the command (0.5 |cmd|, max 1.5 m/s
# instead of 0.5), its weight 0.6 -> 1.0, and curb-ring / block heights up to
# 20 cm (the course's range). ``--warm_start`` from a ``highspeed_stride_stability``
# checkpoint.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStrideStability2-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride_stability2_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride_stability2_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride_stability2_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# High-speed stride stability 3 (highspeed_stride_stability3_env_cfg.py,
# highspeed_stride_stability3_rl_cfg.py): ``highspeed_stride_stability2`` with the
# curb-ring / block command cap raised 3.0 -> 4.5 m/s in 0.25 steps while those
# columns hold terrain level 7, and the face-contact wheel lift gated on losing
# speed (deficit 0.4 |cmd|, not accelerating) instead of a 1.5 m/s ceiling.
# ``--warm_start`` from a ``highspeed_stride_stability2`` checkpoint.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStrideStability3-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride_stability3_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride_stability3_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride_stability3_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# High-speed stride robust (highspeed_stride_robust_env_cfg.py,
# highspeed_stride_robust_rl_cfg.py): the stability line inside the PS envelope
# (no stairs / slopes, obstacles <= 12 cm), on the evaluator's wheel contact,
# with self-contact as a failure, a predictive wheel-clearance loss, the PS
# payload box and lateral point pushes on a robust lane, friction patches and
# fall-gated curricula. ``--warm_start`` from ``highspeed_stride_stability2``
# ``model_2500``.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedStrideRobust-Dhav1w-Phase3",
    env_cfg=dhav1w_highspeed_stride_robust_env_cfg(),
    play_env_cfg=dhav1w_highspeed_stride_robust_env_cfg(play=True),
    rl_cfg=dhav1w_highspeed_stride_robust_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
