"""Task registry for DHAV-1W (DHAV-Hy) velocity tasks on the ``hw-clean`` branch.

Registered tasks:

- ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: xTerra's starter task
  (plain MLP actor, ``phase1_highspeed_env_cfg.py`` + ``rl_cfg.py``).
- ``xTerra-Mjlab-Velocity-HighSpeedVelocityEstimator-Dhav1w-Phase1``: the same
  env with the concurrent velocity-estimator actor (``velocity_estimator_*``).

The hardware-ready line (no-flight gait, tracking 0 to the clean speed) is added
here as new tasks. The old speed line (stride3 -> sprint10 -> Robust3) lives on
the ``rith-run`` branch; its submitted policy is kept in ``submission/``.
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .rl_cfg import Dhav1wVelocityRunner, dhav1w_phase1_ppo_runner_cfg
from .velocity_estimator_env_cfg import dhav1w_velocity_estimator_env_cfg
from .velocity_estimator_rl_cfg import (
    Dhav1wVelocityEstimatorRunner,
    dhav1w_velocity_estimator_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedVelocityEstimator-Dhav1w-Phase1",
    env_cfg=dhav1w_velocity_estimator_env_cfg(),
    play_env_cfg=dhav1w_velocity_estimator_env_cfg(play=True),
    rl_cfg=dhav1w_velocity_estimator_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)
