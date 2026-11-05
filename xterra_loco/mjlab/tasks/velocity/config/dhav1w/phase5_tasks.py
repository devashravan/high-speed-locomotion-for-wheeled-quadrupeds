"""Register the Phase5 tasks (imported by this package's ``__init__.py``).

Kept out of ``__init__.py`` so the Phase1-4 registrations stay untouched.
``XT_STAGE`` (default 7) selects the Phase3 reward/DR stage, as for Phase4;
``XT_X_MAX`` (default 6.0) the forward speed ceiling.
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase5_env_cfg import dhav1w_phase5_env_cfg
from .phase5_rl_cfg import dhav1w_phase5_student_runner_cfg, dhav1w_phase5_teacher_runner_cfg
from .rl_cfg import Dhav1wVelocityRunner

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase5-Teacher",
    env_cfg=dhav1w_phase5_env_cfg(stage=_STAGE, role="teacher"),
    play_env_cfg=dhav1w_phase5_env_cfg(play=True, stage=_STAGE, role="teacher"),
    rl_cfg=dhav1w_phase5_teacher_runner_cfg(stage=_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase5-Student",
    env_cfg=dhav1w_phase5_env_cfg(stage=_STAGE, role="student"),
    play_env_cfg=dhav1w_phase5_env_cfg(play=True, stage=_STAGE, role="student"),
    rl_cfg=dhav1w_phase5_student_runner_cfg(stage=_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase5-Student-Finetune",
    env_cfg=dhav1w_phase5_env_cfg(stage=_STAGE, role="student"),
    play_env_cfg=dhav1w_phase5_env_cfg(play=True, stage=_STAGE, role="student"),
    rl_cfg=dhav1w_phase5_student_runner_cfg(stage=_STAGE, finetune=True),
    runner_cls=Dhav1wVelocityRunner,
)
