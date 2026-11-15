"""Runner cfgs for the two structural speed probes
(``highspeed_stride3_gait_sprint10_structure_env_cfg.py``): Speed6's runner
(12-frame mirror velocity-estimator actor, CaT PPO, std cap 0.4, entropy
0.002, lr 1e-4 fixed), 1000 iterations (Speed6 peaked at 800-1200). Same
network as Speed6: ``--warm_start`` loads strictly (Tall: the checkpoint
moved by ``scripts/mjlab/shift_default_pose.py --to tall``). Register with
``Dhav1wVelocityEstimatorRunner``.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride3_gait_sprint9_rl_cfg import _sprint9_runner_cfg

_KW = {"std_cap": 0.4, "entropy": 0.002, "learning_rate": 1.0e-4, "max_iterations": 1_000}


def dhav1w_highspeed_stride3_gait_sprint10_speed6_knee70_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_speed6_knee70", **_KW)


def dhav1w_highspeed_stride3_gait_sprint10_speed6_tall_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint10_speed6_tall", **_KW)
