"""Register the Phase7 task (imported at the end of ``phase6b_tasks.py``'s package init chain).

``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7``: single-stage adaptive PPO +
CaT on the Phase7 terrain. ``XT_STAGE`` (default 7) as before; Phase7 knobs:
``XT7_FULLSTICK`` (0.30), ``XT7_SWEEP`` (0.12), ``XT7_CAT_MAX`` (0.5), ``XT7_ITERS`` (10000).
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase7_env_cfg import dhav1w_phase7_env_cfg
from .phase7_rl_cfg import Phase7Runner, dhav1w_phase7_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7",
    env_cfg=dhav1w_phase7_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase7_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase7_runner_cfg(stage=_STAGE),
    runner_cls=Phase7Runner,
)

# Phase7b (gait clock + bound prior, narrow CaT, heading, leg-speed exam).
from . import phase7b_tasks  # noqa: E402,F401
