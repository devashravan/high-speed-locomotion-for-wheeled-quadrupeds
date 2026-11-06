"""Register the xTerra DHAV-1W (wheeled) high-speed velocity task.

Registers ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: phase1's
obs/action/reward contract on the high-speed terrain (25 deg slope columns,
uneven ramping to 0.10 m, a 0.20-share 2 m drop). The speed curriculum ramps x
from 0.5 to 1.0 m/s -- a starting baseline, not a ceiling. Pure ROLLING tops out
at WHEEL_MAX_SPEED 40 rad/s x 0.086 m = 3.44 m/s, but that bounds the wheels
rather than the robot, which can also propel itself with its legs; see the
headroom note in ``phase1_highspeed_env_cfg.py``.

Training is stock PPO on a plain MLP actor-critic (``rl/runner.py``); the runner
subclass only asserts the interleaved deploy contract at startup (see
``rl_cfg.py``).
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
)
from .vpies_env_cfg import dhav1w_vpies_env_cfg
from .vpies_rl_cfg import Dhav1wVpiesRunner, dhav1w_vpies_ppo_runner_cfg
from .cpg_rl_cfg import Dhav1wCpgRunner, dhav1w_cpg_ppo_runner_cfg
from .cpg_stable_rl_cfg import dhav1w_cpg_stable_ppo_runner_cfg
from .e6_cpg_locked_env_cfg import dhav1w_cpg_locked_env_cfg
from .e6c_hs6_probe_env_cfg import dhav1w_hs6_probe_env_cfg
from .e1_hs6_env_cfg import dhav1w_hs6_env_cfg
from .e2_cpg_critic_env_cfg import dhav1w_cpg_critic_env_cfg
from .e3_cpg_clearance_env_cfg import dhav1w_cpg_clearance_env_cfg
from .e4_cpg_swing_force_env_cfg import dhav1w_cpg_swing_force_env_cfg
from .e5_cpg_patch_slip_env_cfg import (
    dhav1w_cpg_patch_slip_env_cfg,
    dhav1w_cpg_scheduled_env_cfg,
)
from .new_env_cfg import dhav1w_new_env_cfg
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

# VPIES without scaffold (vpies_env_cfg.py, vpies_rl_cfg.py): the same env,
# rewards and curriculum as Phase1, with 50-frame actor history, a dual
# short/long history encoder and a velocity estimator in front of the MLP head.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedVpies-Dhav1w-Phase1",
    env_cfg=dhav1w_vpies_env_cfg(),
    play_env_cfg=dhav1w_vpies_env_cfg(play=True),
    rl_cfg=dhav1w_vpies_ppo_runner_cfg(),
    runner_cls=Dhav1wVpiesRunner,
)

# Velocity estimator (velocity_estimator_env_cfg.py, velocity_estimator_rl_cfg.py):
# the same env, rewards and curriculum as Phase1, plus the estimator_target
# label group; a concurrent body-velocity estimator feeds the actor MLP.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedVelocityEstimator-Dhav1w-Phase1",
    env_cfg=dhav1w_velocity_estimator_env_cfg(),
    play_env_cfg=dhav1w_velocity_estimator_env_cfg(play=True),
    rl_cfg=dhav1w_velocity_estimator_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# CPG ablation (CPG_IMPLEMENTATION_REPORT.md). All log under
# mjlab/dhav1w_cpg_hybrid; pick the run with --run_name e<k>_s<seed>.
# Every E task uses Dhav1wCpgRunner (NaN obs guard; critic widening on
# --warm_start is a no-op when the critic widths already match).
#   E0  new_env_cfg as is (4.0 m/s ceiling)       critic 414
#   E1  E0 + speed curriculum to 6 m/s (stages)    critic 414
#   E2  E1 + CPG contact states, critic only       critic 418
#   E3  E2 + CPG swing clearance
#   E4  E3 + CPG swing contact force
#   E5  E4 + CPG stance contact-patch slip
#   E5s E5 with the gait scheduled from the commanded speed
_CPG_ABLATION = (
    ("E0", dhav1w_new_env_cfg, Dhav1wCpgRunner),
    ("E1", dhav1w_hs6_env_cfg, Dhav1wCpgRunner),
    ("E2", dhav1w_cpg_critic_env_cfg, Dhav1wCpgRunner),
    ("E3", dhav1w_cpg_clearance_env_cfg, Dhav1wCpgRunner),
    ("E4", dhav1w_cpg_swing_force_env_cfg, Dhav1wCpgRunner),
    ("E5", dhav1w_cpg_patch_slip_env_cfg, Dhav1wCpgRunner),
    ("E5s", dhav1w_cpg_scheduled_env_cfg, Dhav1wCpgRunner),
)
for _tag, _env_fn, _runner in _CPG_ABLATION:
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeedCpg{_tag}-Dhav1w-Phase1",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=dhav1w_cpg_ppo_runner_cfg(),
        runner_cls=_runner,
    )

# E6: speed-scheduled (drive < 3.4 m/s), phase-locked CPG, swing terms gated
# on the commanded speed, contact-point slip, wider forward probe lane, std
# capped at 1.5 (cpg_stable_rl_cfg). E6c: the same minus the CPG (control).
for _tag, _env_fn in (("E6", dhav1w_cpg_locked_env_cfg), ("E6c", dhav1w_hs6_probe_env_cfg)):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeedCpg{_tag}-Dhav1w-Phase1",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=dhav1w_cpg_stable_ppo_runner_cfg(),
        runner_cls=Dhav1wCpgRunner,
    )
