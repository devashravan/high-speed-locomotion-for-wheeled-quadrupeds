"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase15`` (imported from ``phase14_tasks.py``).

Warm start from ``runs/p14_1500/model_1500.pt``. Knobs (env vars, read at registration), see
``docs/phase15.md``; all Phase14 ``XT14_*`` and Phase13 ``XT13_*`` knobs still apply underneath.
``XT15_ITERS`` (2000), ``XT15_LR`` (1e-4), ``XT15_ENTROPY`` (0.0003), ``XT15_BLOCK_DENSITY`` (0.12),
``XT15_IMPACT_W`` (-1), ``XT15_IMPACT_F0`` (700 N), ``XT15_CAT_FRONT`` (0.03), ``XT15_CAT_RAMP_IT`` (300), ``XT15_CAT_MAX`` (0.06),
``XT15_PAYLOAD`` (0.25), ``XT15_HEAVY`` (0.3), ``XT15_KNEE_W`` (-10), ``XT15_KNEE_MIN`` (-2.55 rad),
``XT15_LEVEL_W`` (-5), ``XT15_LEVEL_DEG`` (2), ``XT15_DROP`` (0 m), ``XT15_HIP_W`` (-4), ``XT15_HIP_FREE`` (0.30 rad),
``XT15_CAT_HIP`` (0.03), ``XT15_BEHIND_W`` (-10), ``XT15_FRONT_BACK`` (0.05 m), ``XT15_REAR_BACK`` (0.15 m),
``XT15_GAP_W`` (-10), ``XT15_GAP_MIN`` (0.32 m), ``XT15_GAP_CAT`` (0.28 m), ``XT15_CAT_GAP`` (0.03), ``XT15_RELAX`` (0.4),
``XT15_WARM_TERRAINS`` (Phase14's 9 names), ``XT15_SAVE_EVERY`` (100).
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase15_env_cfg import dhav1w_phase15_env_cfg
from .phase15_rl_cfg import Phase15Runner, dhav1w_phase15_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase15",
    env_cfg=dhav1w_phase15_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase15_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase15_runner_cfg(stage=_STAGE),
    runner_cls=Phase15Runner,
)

# Phase16 (speed > 6 m/s with the gate kept; warm start p15_1000): phase16_tasks.py.
from . import phase16_tasks  # noqa: E402,F401
