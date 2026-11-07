"""Register the Phase6 tasks (imported by this package's ``__init__.py``).

Kept out of ``__init__.py`` so the Phase1-5 registrations stay untouched.
``XT_STAGE`` (default 7) selects the Phase3 reward/DR stage, as for Phase4/5;
``XT6_X_MAX`` (default 9.0) the speed grid's ceiling.
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase6_env_cfg import dhav1w_phase6_env_cfg
from .phase6_rl_cfg import Phase6Runner, dhav1w_phase6_student_runner_cfg, dhav1w_phase6_teacher_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6-Teacher",
    env_cfg=dhav1w_phase6_env_cfg(stage=_STAGE, role="teacher"),
    play_env_cfg=dhav1w_phase6_env_cfg(play=True, stage=_STAGE, role="teacher"),
    rl_cfg=dhav1w_phase6_teacher_runner_cfg(stage=_STAGE),
    runner_cls=Phase6Runner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6-Student",
    env_cfg=dhav1w_phase6_env_cfg(stage=_STAGE, role="student"),
    play_env_cfg=dhav1w_phase6_env_cfg(play=True, stage=_STAGE, role="student"),
    rl_cfg=dhav1w_phase6_student_runner_cfg(stage=_STAGE),
    runner_cls=Phase6Runner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6-Student-Finetune",
    env_cfg=dhav1w_phase6_env_cfg(stage=_STAGE, role="student"),
    play_env_cfg=dhav1w_phase6_env_cfg(play=True, stage=_STAGE, role="student"),
    rl_cfg=dhav1w_phase6_student_runner_cfg(stage=_STAGE, finetune=True),
    runner_cls=Phase6Runner,
)

# Phase6b (ramped tracking reference, speed-aware push, teacher-ceiling distillation).
from . import phase6b_tasks  # noqa: E402,F401
