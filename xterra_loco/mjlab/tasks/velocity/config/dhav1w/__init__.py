"""Task registry for DHAV-1W (DHAV-Hy) velocity tasks on the ``hw-clean`` branch.

Registered tasks:

- ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: xTerra's starter task
  (plain MLP actor, ``phase1_highspeed_env_cfg.py`` + ``rl_cfg.py``).
- ``xTerra-Mjlab-Velocity-HighSpeedVelocityEstimator-Dhav1w-Phase1``: the same
  env with the concurrent velocity-estimator actor (``velocity_estimator_*``).

- ``xTerra-Mjlab-Velocity-HwGait{Roll,Trot,Skim}-Dhav1w-Phase{1,2,3}``: the
  hardware-ready line (``hw_gait_env_cfg.py``, ``hw_gait_rl_cfg.py``), three
  stages, each a ``--warm_start`` of the previous: roll to 3.2 m/s, trot to
  4.5 m/s without flight, skim to 6.5 m/s with short diagonal flights only. The old speed line (stride3 -> sprint10 -> Robust3) lives on
the ``rith-run`` branch; its submitted policy is kept in ``submission/``.
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .rl_cfg import Dhav1wVelocityRunner, dhav1w_phase1_ppo_runner_cfg
from .hw_gait_env_cfg import (
    dhav1w_hw_gait_roll_env_cfg,
    dhav1w_hw_gait_skim_env_cfg,
    dhav1w_hw_gait_trot_env_cfg,
)
from .hw_gait_rl_cfg import (
    dhav1w_hw_gait_roll_ppo_runner_cfg,
    dhav1w_hw_gait_skim_ppo_runner_cfg,
    dhav1w_hw_gait_trot_ppo_runner_cfg,
)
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

# Hardware-ready gait line (hw-clean): stage name, phase, env cfg, runner cfg.
for _name, _phase, _env_fn, _rl_fn in (
    ("Roll", 1, dhav1w_hw_gait_roll_env_cfg, dhav1w_hw_gait_roll_ppo_runner_cfg),
    ("Trot", 2, dhav1w_hw_gait_trot_env_cfg, dhav1w_hw_gait_trot_ppo_runner_cfg),
    ("Skim", 3, dhav1w_hw_gait_skim_env_cfg, dhav1w_hw_gait_skim_ppo_runner_cfg),
):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HwGait{_name}-Dhav1w-Phase{_phase}",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=_rl_fn(),
        runner_cls=Dhav1wVelocityEstimatorRunner,
    )
