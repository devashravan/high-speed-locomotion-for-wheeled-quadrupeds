"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16i`` (imported from ``phase16_tasks.py``).

Warm start from p16h_1400 (``model_1400.pt``). Knobs: ``XT16I_*`` env vars (``docs/phase16i.md``);
``XT16H_*`` and older apply underneath.
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase16i_env_cfg import dhav1w_phase16i_env_cfg
from .phase16i_rl_cfg import Phase16iRunner, dhav1w_phase16i_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16i",
    env_cfg=dhav1w_phase16i_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase16i_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase16i_runner_cfg(stage=_STAGE),
    runner_cls=Phase16iRunner,
)
