"""Runner cfg for the ``highspeed_stride3_gait_sprint7`` task (see
``highspeed_stride3_gait_sprint7_env_cfg.py``).

The gait_sprint6 runner cfg (mirror-equivariant velocity-estimator actor,
``CaTVelocityEstimatorPPO`` on the env's ``cat`` group, std cap 0.35 with
unfreeze on load, entropy 0.001, lr 1e-4, 2000 iterations).
``num_steps_per_env`` must stay 24 (the env cfg's schedules count env steps as
iterations x 24).

Same networks: sprint6 ``model_1999`` loads with ``--warm_start``. Train with
``--max_delay 6``. Register with ``Dhav1wVelocityEstimatorRunner``.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride3_gait_sprint6_rl_cfg import dhav1w_highspeed_stride3_gait_sprint6_ppo_runner_cfg


def dhav1w_highspeed_stride3_gait_sprint7_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return dhav1w_highspeed_stride3_gait_sprint6_ppo_runner_cfg("highspeed_stride3_gait_sprint7")
