"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase11`` (imported from ``phase10_tasks.py``).

Knobs (env vars, read at registration): ``XT11_FALL_UP`` (0.02), ``XT11_FALL_DOWN`` (0.05),
``XT11_FALL_HARD`` (0.12), ``XT11_STEP`` (0.25), ``XT11_EXAM_S`` (4000), ``XT11_DIFF_LO`` / ``_HI`` (0.4 / 0.6),
``XT11_ROWS`` (10), ``XT11_STICK_MAX`` (9.0), ``XT11_NEAR`` (0.25), ``XT11_RUN_START`` (0.25),
``XT11_EPISODE_S`` (20), ``XT11_F_MAX`` (5.2), ``XT11_IMIT_OFF0`` / ``_OFF1`` (5.5 / 7.0),
``XT11_RETRACT_MAX`` (4.5), ``XT11_PROTRACT_W`` (0.5), ``XT11_SPRINT_W`` (1.5), ``XT11_STAGE_A`` (2000),
``XT11_STAGE_RAMP`` (1500), ``XT11_STD_LEG`` (0.8), ``XT11_STD_WHEEL`` (0.4), ``XT11_STD_LEG_INIT`` (0.45),
``XT11_ENTROPY`` (0.004), ``XT11_LR`` (1e-4), ``XT11_ITERS`` (5000).
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase11_env_cfg import dhav1w_phase11_env_cfg
from .phase11_rl_cfg import Phase11Runner, dhav1w_phase11_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase11",
    env_cfg=dhav1w_phase11_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase11_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase11_runner_cfg(stage=_STAGE),
    runner_cls=Phase11Runner,
)

# Phase12 (high speed from scratch): registered in phase12_tasks.py.
from . import phase12_tasks  # noqa: E402,F401
