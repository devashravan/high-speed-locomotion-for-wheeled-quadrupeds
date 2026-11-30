"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16j`` (imported from ``phase16_tasks.py``).

Warm start from p16i_1000 (``model_1000.pt``). Knobs: ``XT16J_*`` env vars (``docs/phase16j.md``);
``XT16I_*, XT16H_*`` and older apply underneath.
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase16j_env_cfg import dhav1w_phase16j_env_cfg
from .phase16j_rl_cfg import Phase16jRunner, dhav1w_phase16j_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16j",
    env_cfg=dhav1w_phase16j_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase16j_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase16j_runner_cfg(stage=_STAGE),
    runner_cls=Phase16jRunner,
)
