"""Runner cfg for ``highspeed_stride3_gait_sprint10_speed`` (the speed probe, see
``highspeed_stride3_gait_sprint10_speed_env_cfg.py``): Sprint9's runner with a
little more exploration so a faster stride can be found (std cap 0.35 -> 0.4,
entropy 0.001 -> 0.002), lr 1e-4 fixed, 3000 iterations (the envelope reaches
9.5 at about iteration 1400 and the rest is time to use it). Train with
``--num_envs 8192`` on the 48 GB GPU if it fits (twice the batch per update).
Register with ``Dhav1wVelocityEstimatorRunner``.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride3_gait_sprint9_rl_cfg import _sprint9_runner_cfg


def dhav1w_highspeed_stride3_gait_sprint10_speed_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_speed", std_cap=0.4, entropy=0.002,
                               learning_rate=1.0e-4, max_iterations=3_000)


def dhav1w_highspeed_stride3_gait_sprint10_speed2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Stage 2 (envelope 7.2 -> 9.5, pause above 30 % falls), 2500 iterations."""
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_speed2", std_cap=0.4, entropy=0.002,
                               learning_rate=1.0e-4, max_iterations=2_500)


def dhav1w_highspeed_stride3_gait_sprint10_speed3_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Speed3 (stride + payload, envelope follows the measured speed), 2000 iterations."""
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_speed3", std_cap=0.4, entropy=0.002,
                               learning_rate=1.0e-4, max_iterations=2_000)


def dhav1w_highspeed_stride3_gait_sprint10_speed3b_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Speed3b (Speed3 with the probe's payload), 2000 iterations."""
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_speed3b", std_cap=0.4, entropy=0.002,
                               learning_rate=1.0e-4, max_iterations=2_000)


def dhav1w_highspeed_stride3_gait_sprint10_speed4_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Speed4 (payload, push, random rough at model_700's speed), 2000 iterations."""
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_speed4", std_cap=0.4, entropy=0.002,
                               learning_rate=1.0e-4, max_iterations=2_000)


def dhav1w_highspeed_stride3_gait_sprint10_speed5_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Speed5 (wheel spin in the world, taller stance leg, ratio envelope 0.84), 1500 iterations."""
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_speed5", std_cap=0.4, entropy=0.002,
                               learning_rate=1.0e-4, max_iterations=1_500)


def dhav1w_highspeed_stride3_gait_sprint10_speed6_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Speed6 (front stance: one-sided rim match, front landing, front-stance pitch), 1500 iterations."""
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_speed6", std_cap=0.4, entropy=0.002,
                               learning_rate=1.0e-4, max_iterations=1_500)
