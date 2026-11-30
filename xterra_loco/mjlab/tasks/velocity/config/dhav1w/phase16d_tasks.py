"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16d`` (imported from ``phase16_tasks.py``).

Warm start from p16c_2200. Knobs: ``XT16D_*`` env vars (``docs/phase16d.md``); ``XT16C_*`` / ``XT16B_*`` apply underneath.
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase16d_env_cfg import dhav1w_phase16d_env_cfg
from .phase16d_rl_cfg import Phase16dRunner, dhav1w_phase16d_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16d",
    env_cfg=dhav1w_phase16d_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase16d_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase16d_runner_cfg(stage=_STAGE),
    runner_cls=Phase16dRunner,
)
