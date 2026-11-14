"""Runner cfgs for the ``highspeed_stride3_gait_sprint9`` tasks (see
``highspeed_stride3_gait_sprint9_env_cfg.py``).

The gait_sprint8 runner cfg (mirror-equivariant velocity-estimator actor,
``CaTVelocityEstimatorPPO`` on the env's ``cat`` group) with sprint8's
exploration settings reverted (sprint8 results: the std 0.5 / entropy 0.003
noise pressed the calf into its stop and the adaptive-KL schedule collapsed
the learning rate to 1e-5 in the first iteration):

* main (``..._ppo_runner_cfg``): std cap 0.35, entropy 0.001, lr 1e-4 with a
  FIXED schedule, 3000 iterations (the envelope curriculum needs time to walk
  6.9 -> 9.0 m/s);
* polish (``..._polish_ppo_runner_cfg``): warm start from the best main
  checkpoint, std cap 0.25, entropy 0.0005, lr 5e-5 fixed, 600 iterations.

``num_steps_per_env`` must stay 24 (the env cfg's schedules count env steps as
iterations x 24). The 16-frame variant uses its own experiment folder: an
architecture change, commit the cfg with its checkpoint. Register with
``Dhav1wVelocityEstimatorRunner``.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride3_gait_sprint5_env_cfg import _STEPS_PER_IT
from .highspeed_stride3_gait_sprint6_rl_cfg import dhav1w_highspeed_stride3_gait_sprint6_ppo_runner_cfg

_MAIN = {"std_cap": 0.35, "entropy": 0.001, "learning_rate": 1.0e-4, "max_iterations": 3_000}
_POLISH = {"std_cap": 0.25, "entropy": 0.0005, "learning_rate": 5.0e-5, "max_iterations": 600}


def _sprint9_runner_cfg(experiment: str, std_cap: float, entropy: float, learning_rate: float,
                        max_iterations: int) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint6_ppo_runner_cfg(experiment)  # already a deep copy
    assert cfg.actor.mirror, "built for the mirror-equivariant actor"
    assert cfg.num_steps_per_env == _STEPS_PER_IT, cfg.num_steps_per_env
    lo, _hi = cfg.actor.distribution_cfg["std_range"]
    cfg.actor.distribution_cfg = {**cfg.actor.distribution_cfg, "std_range": (lo, std_cap)}
    cfg.algorithm.entropy_coef = entropy
    cfg.algorithm.learning_rate = learning_rate
    cfg.algorithm.schedule = "fixed"
    cfg.max_iterations = max_iterations
    return cfg


def dhav1w_highspeed_stride3_gait_sprint9_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint9", **_MAIN)


def dhav1w_highspeed_stride3_gait_sprint9_hist16_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint9_hist16", **_MAIN)


def dhav1w_highspeed_stride3_gait_sprint9_polish_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint9_polish", **_POLISH)


def dhav1w_highspeed_stride3_gait_sprint9_hist16_polish_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint9_hist16_polish", **_POLISH)


def dhav1w_highspeed_stride3_gait_sprint9_tall_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint9_runner_cfg("highspeed_stride3_gait_sprint9_tall", **_MAIN)
