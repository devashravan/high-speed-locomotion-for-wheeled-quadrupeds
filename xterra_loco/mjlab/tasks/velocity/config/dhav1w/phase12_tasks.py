"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase12`` (imported from ``phase11_tasks.py``).

Trained from random weights. Knobs (env vars, read at registration), see ``docs/phase12.md``:
``XT12_ITERS`` (12000), ``XT12_LR`` (1e-3), ``XT12_ENTROPY`` (0.005), ``XT12_FALL_UP`` / ``_DOWN`` / ``_HARD``
(0.015 / 0.04 / 0.10), ``XT12_STEP`` (0.25), ``XT12_EXAM_S`` (4000), ``XT12_STICK_MAX`` (10), ``XT12_F_MAX`` (6),
``XT12_ROWS`` (10), ``XT12_ROWS_START`` (2), ``XT12_UNLOCK_FAIL`` / ``XT12_RELOCK_FAIL`` (0.08 / 0.20),
``XT12_LP_MIX`` (0.5), ``XT12_IMIT_ITERS`` / ``XT12_RELAX_ITERS`` (2000 / 2000), ``XT12_STAGE_A`` /
``XT12_STAGE_RAMP`` (3000 / 3000), ``XT12_CAT_RAMP`` (1000), ``XT12_CAT_MAX`` (0.6), ``XT12_CAT_SELF`` (0.5),
``XT12_CAT_LEG`` (0.15), ``XT12_SELF_TERM_ITER`` (300), ``XT12_SELF_FORCE`` (5 N), ``XT12_SELF_W`` (-5),
``XT12_TERM_W`` (-200), ``XT12_RESERVE_W`` (-1), ``XT12_RETRACT_MAX`` (5.0).
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase12_env_cfg import dhav1w_phase12_env_cfg
from .phase12_rl_cfg import Phase12Runner, dhav1w_phase12_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase12",
    env_cfg=dhav1w_phase12_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase12_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase12_runner_cfg(stage=_STAGE),
    runner_cls=Phase12Runner,
)

# Phase13 (competition terrain, evaluator wheels, warm start p8_4400_mirror): phase13_tasks.py.
from . import phase13_tasks  # noqa: E402,F401
