"""Runner cfgs for the ``highspeed_stride3_gait_sprint10`` tasks (see
``highspeed_stride3_gait_sprint10_env_cfg.py``): Sprint9's settings (std cap
0.35, entropy 0.001, lr 1e-4 fixed), 2000 iterations from a Sprint9
checkpoint, one experiment folder per variant. Register with
``Dhav1wVelocityEstimatorRunner``.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride3_gait_sprint9_rl_cfg import _sprint9_runner_cfg

_MAIN = {"std_cap": 0.35, "entropy": 0.001, "learning_rate": 1.0e-4, "max_iterations": 2_000}


def dhav1w_highspeed_stride3_gait_sprint10_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10", **_MAIN)


def dhav1w_highspeed_stride3_gait_sprint10_gap_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_gap", **_MAIN)


def dhav1w_highspeed_stride3_gait_sprint10_spread_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_spread", **_MAIN)
