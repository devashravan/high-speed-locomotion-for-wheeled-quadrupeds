"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase14`` (imported from ``phase13_tasks.py``).

Warm start from ``runs/p13_3500/model_3500.pt``. Knobs (env vars, read at registration), see
``docs/phase14.md``; all Phase13 ``XT13_*`` knobs still apply underneath.
``XT14_ITERS`` (2500), ``XT14_LR`` (1e-4), ``XT14_ENTROPY`` (0.0003), ``XT14_STD_LEG`` / ``_WHEEL`` (0.35 / 0.25),
``XT14_Y_MIN`` (0.18 m), ``XT14_WIDTH_W`` (-5), ``XT14_X_FRONT`` (0.12 m), ``XT14_FRONT_W`` (-10),
``XT14_GAP_MIN`` (0.35 m), ``XT14_GAP_W`` (-10), ``XT14_SELF_W`` (-10), ``XT14_DROP`` (0.06 m),
``XT14_HEIGHT_W`` (-20), ``XT14_STROKE_W`` (2.0), ``XT14_RESERVE_W`` (-1.5), ``XT14_STACKED`` (0.15),
``XT14_NEAR`` (0.5), ``XT14_WARM_TERRAINS`` (Phase13's 8 names), ``XT14_SAVE_EVERY`` (100).
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase14_env_cfg import dhav1w_phase14_env_cfg
from .phase14_rl_cfg import Phase14Runner, dhav1w_phase14_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase14",
    env_cfg=dhav1w_phase14_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase14_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase14_runner_cfg(stage=_STAGE),
    runner_cls=Phase14Runner,
)

# Phase15 (blocks, stance constraint, sweep payload, knee fold; warm start p14_1500): phase15_tasks.py.
from . import phase15_tasks  # noqa: E402,F401
