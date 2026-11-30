"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase13`` (imported from ``phase12_tasks.py``).

Warm start from ``p8_4400_mirror``. Knobs (env vars, read at registration), see ``docs/phase13.md``:
``XT13_ITERS`` (5000), ``XT13_LR`` (1e-4), ``XT13_ENTROPY`` (0.002), ``XT13_STD_LEG`` / ``_WHEEL`` (0.5 / 0.4),
``XT13_STD_LEG_INIT`` (0.30), ``XT13_FALL_UP`` / ``_DOWN`` / ``_HARD`` (0.10 / 0.20 / 0.35), ``XT13_EXAM_S`` (3000),
``XT13_ROWS`` (10), ``XT13_LP_MIX`` (0.25), ``XT13_ROLL_LO`` / ``_HI`` (0.005 / 0.015 m), ``XT13_STROKE_W`` (1.5),
``XT13_SPRINT_W`` (2.0), ``XT13_PROTRACT_W`` (0.75), ``XT13_RESERVE_W`` (-1), ``XT13_SPEED_RESERVE_W`` (-1),
``XT13_LIMITS_X`` (3), ``XT13_FLIGHT_W`` (-0.5), ``XT13_SELF_W`` (-5), ``XT13_SELF_FORCE`` (5 N),
``XT13_TERM_W`` (-200), ``XT13_CAT_MAX`` (0.05), ``XT13_SAVE_EVERY`` (100).
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase13_env_cfg import dhav1w_phase13_env_cfg
from .phase13_rl_cfg import Phase13Runner, dhav1w_phase13_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase13",
    env_cfg=dhav1w_phase13_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase13_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase13_runner_cfg(stage=_STAGE),
    runner_cls=Phase13Runner,
)

# Phase14 (stance, ride height, leg drive; warm start p13_3500): phase14_tasks.py.
from . import phase14_tasks  # noqa: E402,F401
