"""Register the Phase6b tasks (imported at the end of ``phase6_tasks.py``)."""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase6b_env_cfg import dhav1w_phase6b_env_cfg
from .phase6b_rl_cfg import (
    Phase6bRunner,
    dhav1w_phase6b_student_runner_cfg,
    dhav1w_phase6b_teacher_runner_cfg,
)

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6b-Teacher",
    env_cfg=dhav1w_phase6b_env_cfg(stage=_STAGE, role="teacher"),
    play_env_cfg=dhav1w_phase6b_env_cfg(play=True, stage=_STAGE, role="teacher"),
    rl_cfg=dhav1w_phase6b_teacher_runner_cfg(stage=_STAGE),
    runner_cls=Phase6bRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6b-Student",
    env_cfg=dhav1w_phase6b_env_cfg(stage=_STAGE, role="student"),
    play_env_cfg=dhav1w_phase6b_env_cfg(play=True, stage=_STAGE, role="student"),
    rl_cfg=dhav1w_phase6b_student_runner_cfg(stage=_STAGE),
    runner_cls=Phase6bRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6b-Student-Finetune",
    env_cfg=dhav1w_phase6b_env_cfg(stage=_STAGE, role="student"),
    play_env_cfg=dhav1w_phase6b_env_cfg(play=True, stage=_STAGE, role="student"),
    rl_cfg=dhav1w_phase6b_student_runner_cfg(stage=_STAGE, finetune=True),
    runner_cls=Phase6bRunner,
)
