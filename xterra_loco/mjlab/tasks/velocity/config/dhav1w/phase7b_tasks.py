"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7b`` (imported from ``phase7_tasks.py``).

Knobs: ``XT7B_GAIT_W`` (1.0), ``XT7B_FULLSTICK`` (0.15), ``XT7_SWEEP`` (0.12),
``XT7_CAT_MAX`` (0.5), ``XT7_LR`` (1e-5), ``XT7_ITERS`` (10000).
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase7b_env_cfg import dhav1w_phase7b_env_cfg
from .phase7b_rl_cfg import Phase7bRunner, dhav1w_phase7b_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7b",
    env_cfg=dhav1w_phase7b_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase7b_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase7b_runner_cfg(stage=_STAGE),
    runner_cls=Phase7bRunner,
)

# Phase8 (imitation-relaxation gait, terrain-local speed, straight-line hold).
from . import phase8_tasks  # noqa: E402,F401
