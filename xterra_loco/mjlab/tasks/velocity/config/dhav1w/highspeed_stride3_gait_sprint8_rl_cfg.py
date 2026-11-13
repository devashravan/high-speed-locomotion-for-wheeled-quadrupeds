"""Runner cfgs for the ``highspeed_stride3_gait_sprint8`` tasks (see
``highspeed_stride3_gait_sprint8_env_cfg.py``).

The gait_sprint6 runner cfg (mirror-equivariant velocity-estimator actor,
``CaTVelocityEstimatorPPO`` on the env's ``cat`` group) with exploration
reopened so the gait can move: ten warm starts in a row at lr 1e-4, std cap
0.35 and entropy 0.001 left too little; the trot came back only in sprint7's
first ~200 iterations and faded.

* explore (``..._ppo_runner_cfg``): std cap 0.35 -> 0.5 (all 16 dims: the
  distribution has one range; wheels at 0.5 x 5 = 2.5 rad/s of noise, what
  gait_sprint model_700 trained with), entropy 0.001 -> 0.003, lr 1e-4 ->
  3e-4 (adaptive KL 0.01), 1500 iterations;
* polish (``..._polish_ppo_runner_cfg``): warm start from the best explore
  checkpoint, std cap 0.25, entropy 0.0005, lr 1e-4, 500 iterations.

``num_steps_per_env`` must stay 24 (the env cfg's schedules count env steps as
iterations x 24). Variant B (12-frame actor) uses the same cfgs with its own
experiment folder: an architecture change, commit the cfg with its checkpoint.
Train with ``--max_delay 8``. Register with ``Dhav1wVelocityEstimatorRunner``.
"""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_stride3_gait_sprint5_env_cfg import _STEPS_PER_IT
from .highspeed_stride3_gait_sprint6_rl_cfg import dhav1w_highspeed_stride3_gait_sprint6_ppo_runner_cfg

_EXPLORE = {"std_cap": 0.5, "entropy": 0.003, "learning_rate": 3.0e-4, "max_iterations": 1_500}
_POLISH = {"std_cap": 0.25, "entropy": 0.0005, "learning_rate": 1.0e-4, "max_iterations": 500}


def _sprint8_runner_cfg(experiment: str, std_cap: float, entropy: float, learning_rate: float,
                        max_iterations: int) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint6_ppo_runner_cfg(experiment)  # already a deep copy
    assert cfg.actor.mirror, "built for the mirror-equivariant actor"
    assert cfg.num_steps_per_env == _STEPS_PER_IT, cfg.num_steps_per_env
    lo, hi = cfg.actor.distribution_cfg["std_range"]
    assert hi == 0.35, cfg.actor.distribution_cfg
    cfg.actor.distribution_cfg = {**cfg.actor.distribution_cfg, "std_range": (lo, std_cap)}
    assert cfg.algorithm.entropy_coef == 0.001 and cfg.algorithm.learning_rate == 1.0e-4, \
        (cfg.algorithm.entropy_coef, cfg.algorithm.learning_rate)
    cfg.algorithm.entropy_coef = entropy
    cfg.algorithm.learning_rate = learning_rate
    cfg.max_iterations = max_iterations
    return cfg


def dhav1w_highspeed_stride3_gait_sprint8_ppo_runner_cfg(
    experiment: str = "highspeed_stride3_gait_sprint8",
) -> RslRlOnPolicyRunnerCfg:
    """Explore stage (variant A; ``experiment`` names the log folder)."""
    return _sprint8_runner_cfg(experiment, **_EXPLORE)


def dhav1w_highspeed_stride3_gait_sprint8_hist12_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Explore stage, variant B (12-frame actor): own experiment folder."""
    return _sprint8_runner_cfg("highspeed_stride3_gait_sprint8_hist12", **_EXPLORE)


def dhav1w_highspeed_stride3_gait_sprint8_polish_ppo_runner_cfg(
    experiment: str = "highspeed_stride3_gait_sprint8_polish",
) -> RslRlOnPolicyRunnerCfg:
    """Polish stage: warm start from the best explore checkpoint."""
    return _sprint8_runner_cfg(experiment, **_POLISH)


def dhav1w_highspeed_stride3_gait_sprint8_hist12_polish_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _sprint8_runner_cfg("highspeed_stride3_gait_sprint8_hist12_polish", **_POLISH)
