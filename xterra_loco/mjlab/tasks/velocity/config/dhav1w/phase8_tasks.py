"""Register ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase8`` (imported from ``phase7b_tasks.py``).

Knobs (env vars, read at registration): ``XT8_GAIT`` (trot), ``XT8_IMIT_W`` (3.0),
``XT8_RELAX_W`` (0.75), ``XT8_IMIT_ITERS`` (1000), ``XT8_RELAX_ITERS`` (1500),
``XT8_STRAIGHT`` (0.30), ``XT8_STRAIGHT_W`` (2.0), ``XT8_STICK_MAX`` (6.5),
``XT8_SEED_BASE`` (3.6), ``XT8_ITERS`` (8000), plus Phase7's ``XT7_LR``, ``XT7_CAT_MAX``, ``XT7_SWEEP``.
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase3_env_cfg import phase3_stage
from .phase8_env_cfg import dhav1w_phase8_env_cfg
from .phase8_rl_cfg import Phase8Runner, dhav1w_phase8_runner_cfg

_STAGE = phase3_stage()

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase8",
    env_cfg=dhav1w_phase8_env_cfg(stage=_STAGE),
    play_env_cfg=dhav1w_phase8_env_cfg(play=True, stage=_STAGE),
    rl_cfg=dhav1w_phase8_runner_cfg(stage=_STAGE),
    runner_cls=Phase8Runner,
)

# Phase10 (Phase8 + mirror-symmetric actor, leg-propulsion rewards, strict fall exam).
from . import phase10_tasks  # noqa: E402,F401
