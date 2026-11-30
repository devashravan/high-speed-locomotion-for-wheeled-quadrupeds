"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16b`` (imported from ``phase16_tasks.py``).

Warm start from p16_1000 (``runs/p16_1000/model_1000.pt``). Knobs: ``XT16B_*`` env vars, read at
registration (``docs/phase16b.md``); Phase16 ``XT16_*`` and older knobs still apply underneath.
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase16b_env_cfg import dhav1w_phase16b_env_cfg
from .phase16b_rl_cfg import Phase16bRunner, dhav1w_phase16b_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16b",
    env_cfg=dhav1w_phase16b_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase16b_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase16b_runner_cfg(stage=_STAGE),
    runner_cls=Phase16bRunner,
)
