"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16c`` (imported from ``phase16_tasks.py``).

Warm start from p16b_2700. Knobs: ``XT16C_*`` env vars (``docs/phase16c.md``); ``XT16B_*`` and older apply underneath.
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase16c_env_cfg import dhav1w_phase16c_env_cfg
from .phase16c_rl_cfg import Phase16cRunner, dhav1w_phase16c_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16c",
    env_cfg=dhav1w_phase16c_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase16c_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase16c_runner_cfg(stage=_STAGE),
    runner_cls=Phase16cRunner,
)
