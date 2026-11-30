"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16h`` (imported from ``phase16_tasks.py``).

Warm start from baseline B1 p1_2159 (``model_2159.pt``), teacher = its ``model_2159_jit.pt``
(``XT16H_TEACHER``). Knobs: ``XT16H_*`` env vars (``docs/phase16h.md``); ``XT16G_*`` and older apply underneath.
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase16h_env_cfg import dhav1w_phase16h_env_cfg
from .phase16h_rl_cfg import Phase16hRunner, dhav1w_phase16h_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16h",
    env_cfg=dhav1w_phase16h_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase16h_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase16h_runner_cfg(stage=_STAGE),
    runner_cls=Phase16hRunner,
)
