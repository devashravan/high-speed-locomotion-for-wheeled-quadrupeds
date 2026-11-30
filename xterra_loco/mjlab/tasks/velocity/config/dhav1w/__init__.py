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
from .phase3_env_cfg import dhav1w_phase3_env_cfg, phase3_stage
from .phase4_env_cfg import dhav1w_phase4_env_cfg
from .rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
    dhav1w_phase2_ppo_runner_cfg,
    dhav1w_phase3_ppo_runner_cfg,
    dhav1w_phase4_student_runner_cfg,
    dhav1w_phase4_teacher_runner_cfg,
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
# (1-7, cumulative) comes from the env var XT_STAGE, read here at registration.
_P3_STAGE = phase3_stage()
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3",
    env_cfg=dhav1w_phase3_env_cfg(stage=_P3_STAGE),
    play_env_cfg=dhav1w_phase3_env_cfg(play=True, stage=_P3_STAGE),
    rl_cfg=dhav1w_phase3_ppo_runner_cfg(stage=_P3_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase4: privileged teacher -> blind student (see phase4_env_cfg.py and
# rl/teacher_student.py). Same XT_STAGE as Phase3; the student's actor history
# comes from XT_STUDENT_HISTORY (default 24) and its teacher from XTERRA_TEACHER.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Teacher",
    env_cfg=dhav1w_phase4_env_cfg(stage=_P3_STAGE, role="teacher"),
    play_env_cfg=dhav1w_phase4_env_cfg(play=True, stage=_P3_STAGE, role="teacher"),
    rl_cfg=dhav1w_phase4_teacher_runner_cfg(stage=_P3_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Student",
    env_cfg=dhav1w_phase4_env_cfg(stage=_P3_STAGE, role="student"),
    play_env_cfg=dhav1w_phase4_env_cfg(play=True, stage=_P3_STAGE, role="student"),
    rl_cfg=dhav1w_phase4_student_runner_cfg(stage=_P3_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Student-Finetune",
    env_cfg=dhav1w_phase4_env_cfg(stage=_P3_STAGE, role="student"),
    play_env_cfg=dhav1w_phase4_env_cfg(play=True, stage=_P3_STAGE, role="student"),
    rl_cfg=dhav1w_phase4_student_runner_cfg(stage=_P3_STAGE, finetune=True),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase5 (speed above the rolling limit): registered in phase5_tasks.py.
from . import phase5_tasks  # noqa: E402,F401

# Phase6 (terrain x difficulty speed grid, adaptive gait/guidance): registered in phase6_tasks.py.
from . import phase6_tasks  # noqa: E402,F401

# Phase7 (single-stage adaptive PPO + CaT, no teacher): registered in phase7_tasks.py.
from . import phase7_tasks  # noqa: E402,F401
