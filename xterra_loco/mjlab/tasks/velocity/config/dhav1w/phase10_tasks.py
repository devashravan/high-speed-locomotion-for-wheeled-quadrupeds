"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase10`` (imported from ``phase8_tasks.py``).

Knobs (env vars, read at registration): ``XT10_FALL_UP`` (0.01), ``XT10_FALL_DOWN`` (0.025),
``XT10_FALL_HARD`` (0.08), ``XT10_EXAM_EPISODES`` (120), ``XT10_CAP_STEP`` (0.15), ``XT10_FLAT_MAX`` (7.0),
``XT10_FLAT_W`` (1.5), ``XT10_RETRACT_W`` (1.0), ``XT10_BRAKE_W`` (3e-3), ``XT10_AIR_W`` (1.0),
``XT10_DASH`` (0.25), ``XT10_ITERS`` (4000), plus Phase8's ``XT8_*`` and Phase7's ``XT7_LR``.
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase10_env_cfg import dhav1w_phase10_env_cfg
from .phase10_rl_cfg import Phase10Runner, dhav1w_phase10_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase10",
    env_cfg=dhav1w_phase10_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase10_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase10_runner_cfg(stage=_STAGE),
    runner_cls=Phase10Runner,
)

# Phase11 (speed stage from p8_4400_mirror).
from . import phase11_tasks  # noqa: E402,F401
