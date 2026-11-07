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

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .phase2_env_cfg import dhav1w_phase2_env_cfg
from .phase3_env_cfg import dhav1w_phase3_env_cfg, dhav1w_phase3_tg_teacher_env_cfg, phase3_stage
from .rl_cfg import (
    Dhav1wTGTeacherRunner,
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
    dhav1w_phase2_ppo_runner_cfg,
    dhav1w_phase3_ppo_runner_cfg,
    dhav1w_phase3_tg_teacher_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase2: velocity-estimator actor + tracking-gated speed / terrain curricula
# (see phase2_env_cfg.py). Separate task so phase1 checkpoints stay loadable.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_env_cfg(),
    play_env_cfg=dhav1w_phase2_env_cfg(play=True),
    rl_cfg=dhav1w_phase2_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3: stairs, energy, stepping, sideways (see phase3_env_cfg.py). The stage
# (1-8, cumulative) comes from the env var XT_STAGE, read here at registration.
_P3_STAGE = phase3_stage()
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3",
    env_cfg=dhav1w_phase3_env_cfg(stage=_P3_STAGE),
    play_env_cfg=dhav1w_phase3_env_cfg(play=True, stage=_P3_STAGE),
    rl_cfg=dhav1w_phase3_ppo_runner_cfg(stage=_P3_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3 stage 5d: TG teacher (docs/superpowers/specs/2026-11-07-tg-teacher-design.md). PPO from
# scratch on the 385-d teacher group through the gait-clock trajectory generator (20-d residual);
# sample-mode clock. Independent of XT_STAGE.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Teacher",
    env_cfg=dhav1w_phase3_tg_teacher_env_cfg(),
    play_env_cfg=dhav1w_phase3_tg_teacher_env_cfg(play=True),
    rl_cfg=dhav1w_phase3_tg_teacher_ppo_runner_cfg(),
    runner_cls=Dhav1wTGTeacherRunner,
)
