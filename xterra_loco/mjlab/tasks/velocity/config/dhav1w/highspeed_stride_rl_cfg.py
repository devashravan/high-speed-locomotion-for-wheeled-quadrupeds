"""Runner cfgs for the ``highspeed_stride`` tasks (see ``highspeed_stride_env_cfg.py``).

Build on :func:`.highspeed_run_rl_cfg.dhav1w_highspeed_run_trot_ppo_runner_cfg`:
the same velocity-estimator actor, widths, activation, critic, std cap (0.5)
and mirror OFF (a stroke trot is not left/right symmetric at an instant), so a
``highspeed_run`` checkpoint loads with ``--warm_start``. Register with
``Dhav1wVelocityEstimatorRunner``.

Only change: entropy 0.005 -> 0.008. A warm start restores the action std of a
policy that has settled on rolling; the extra entropy lets the leg std grow
back toward the 0.5 cap so the stroke can be found (the wheels already sit at
the cap, which bounds their noise).
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .highspeed_run_rl_cfg import dhav1w_highspeed_run_trot_ppo_runner_cfg


def _highspeed_stride_ppo_runner_cfg(warm: bool) -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_highspeed_run_trot_ppo_runner_cfg())
    cfg.algorithm.entropy_coef = 0.008
    cfg.max_iterations = 4_000 if warm else 6_000
    cfg.experiment_name = (
        "mjlab/dhav1w_highspeed_stride_warm" if warm else "mjlab/dhav1w_highspeed_stride"
    )
    return cfg


def dhav1w_highspeed_stride_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _highspeed_stride_ppo_runner_cfg(warm=False)


def dhav1w_highspeed_stride_warm_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _highspeed_stride_ppo_runner_cfg(warm=True)
