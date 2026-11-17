"""Runner cfgs for the SpeedX speed specialist
(``highspeed_stride3_gait_sprint10_speedx_env_cfg.py``): Speed6's runner
(12-frame mirror velocity-estimator actor, CaT PPO, no anchor, lr 1e-4
fixed), 1500 iterations, entropy 0.002 -> 0.004 so the warm-started gait can
move. Same network as Speed6: ``--warm_start`` loads strictly (Tall: the
checkpoint moved by ``scripts/mjlab/shift_default_pose.py --to tall``).
Register with ``Dhav1wVelocityEstimatorRunner``. Run 3 seeds per variant
(``--seed``) and compare mean held speed over checkpoints.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride3_gait_sprint9_rl_cfg import _sprint9_runner_cfg

_KW = {"std_cap": 0.4, "entropy": 0.004, "learning_rate": 1.0e-4, "max_iterations": 1_500}


def dhav1w_highspeed_stride3_gait_sprint10_speedx_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_speedx", **_KW)


def dhav1w_highspeed_stride3_gait_sprint10_speedx_kd1_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_speedx_kd1", **_KW)


def dhav1w_highspeed_stride3_gait_sprint10_speedx_tall_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_speedx_tall", **_KW)
