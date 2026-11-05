"""Runner cfgs for the ``highspeed_run`` tasks (see ``highspeed_run_env_cfg.py``).

Build on :func:`.velocity_estimator_rl_cfg.dhav1w_velocity_estimator_ppo_runner_cfg`:
the same velocity-estimator actor, widths, activation, critic and PPO constants,
so the network is the velocity-estimator one. Trained from scratch; register
with ``Dhav1wVelocityEstimatorRunner``.

C1. Exploration for a gait the policy has never seen: entropy 0.005
    (soumil_old Stage 5: 0.003). The action std cap stays at Stage 5's 0.5: the
    first run used 1.0, the wheel std sat at that cap for 1100 iterations
    (+-5 rad/s of target noise) and the at-cap falls (13-27 %) held the speed
    cap at 0.5 m/s. The legs (~0.4) never reached either cap.

Mirror (soumil_old Stage 4: mirror-equivariant mean action): ON for the bound,
OFF for the trot. The mirrored mean action is exactly left/right symmetric at a
symmetric state, and a straight run from rest is one, so the deterministic
policy cannot break into a diagonal trot (the two diagonals are mirror images,
half a period apart). A bound is mirror-symmetric. ``mirror`` is a forward-pass
option of the same network: it changes no weights.
"""

import copy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .velocity_estimator_rl_cfg import dhav1w_velocity_estimator_ppo_runner_cfg


def _highspeed_run_ppo_runner_cfg(gait: str) -> RslRlOnPolicyRunnerCfg:
    assert gait in ("trot", "bound"), gait
    cfg = copy.deepcopy(dhav1w_velocity_estimator_ppo_runner_cfg())
    cfg.algorithm.entropy_coef = 0.005
    cfg.actor.distribution_cfg = {
        **cfg.actor.distribution_cfg, "std_range": (1e-6, 0.5),
    }
    cfg.actor.mirror = gait == "bound"
    cfg.max_iterations = 6_000
    cfg.experiment_name = f"mjlab/dhav1w_highspeed_run_{gait}"
    return cfg


def dhav1w_highspeed_run_trot_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _highspeed_run_ppo_runner_cfg("trot")


def dhav1w_highspeed_run_bound_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return _highspeed_run_ppo_runner_cfg("bound")
