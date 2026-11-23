"""Runner cfg for the hardware-ready gait tasks (``hw_gait_env_cfg.py``).

Actor: the 12-frame velocity-estimator MLP [512, 256, 128] (ELU), left-right
mirror-equivariant, with Deva's torque-compensated wheel feed-forward
(``rl/wheel_feedforward.py``) on from the first update, so the wheel outputs
are residuals on a skid-steer target. Algorithm: CaT PPO (``rl/cat_ppo.py``)
reading the ``cat`` group, with the std projected into its caps after every
update (Arpit / Deva) and mean-action exam envs when the curriculum keeps an
exam group. All three stages share the network, so each warm-starts the last.

Architecture is fixed here for the whole line; commit any change together with
the checkpoint it produced (README section 1).
"""

from __future__ import annotations

import copy
import dataclasses

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import CaTVelocityEstimatorPpoCfg, VelocityEstimatorModelCfg

from .hw_gait_env_cfg import CAT_GROUP
from .velocity_estimator_rl_cfg import dhav1w_velocity_estimator_ppo_runner_cfg

WHEEL_FF = {
    "compensated": True,
    "half_track": 0.1976, "radius": 0.086, "scale": 5.0,
    "ramp_updates": 1,          # from scratch: the feed-forward is the wheel command from the start
    "window": 6,                # mean command over the newest 6 of 12 frames (0.12 s)
    "max_speed": 40.0, "total_max_speed": 45.0, "kd": 0.5,
    "roll_torque": 0.76, "roll_damping": 0.0, "fade_speed": 1.0,
    "turn_torque": 5.0, "turn_wz_ref": 0.5,
}

_ITERATIONS = {1: 2000, 2: 2500, 3: 3000}


def dhav1w_hw_gait_ppo_runner_cfg(stage: int = 1) -> RslRlOnPolicyRunnerCfg:
    cfg = copy.deepcopy(dhav1w_velocity_estimator_ppo_runner_cfg())
    cfg.actor = VelocityEstimatorModelCfg(
        **{f.name: getattr(cfg.actor, f.name) for f in dataclasses.fields(RslRlModelCfg) if f.name != "class_name"},
        wheel_ff=dict(WHEEL_FF),
        mirror=True,
    )
    cfg.actor.hidden_dims = (512, 256, 128)
    cfg.actor.activation = "elu"
    cfg.actor.obs_normalization = False          # the mirror needs 0 as the mirror point
    cfg.actor.distribution_cfg = {
        "class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar", "std_range": (1.0e-6, 0.6)}
    base = cfg.algorithm
    cfg.algorithm = CaTVelocityEstimatorPpoCfg(
        **{f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.name != "class_name"},
    )
    cfg.algorithm.cat_group = CAT_GROUP
    cfg.algorithm.project_std = True
    cfg.algorithm.wheel_std_max = 0.4            # 2 rad/s of wheel-speed noise
    cfg.algorithm.leg_std_max = 0.6
    cfg.algorithm.entropy_coef = 0.003
    cfg.algorithm.learning_rate = 1.0e-3
    cfg.algorithm.schedule = "adaptive"
    cfg.algorithm.desired_kl = 0.01
    cfg.max_iterations = _ITERATIONS[stage]
    cfg.save_interval = 100
    cfg.experiment_name = "mjlab/dhav1w_hw_gait"
    return cfg


def dhav1w_hw_gait_roll_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return dhav1w_hw_gait_ppo_runner_cfg(1)


def dhav1w_hw_gait_trot_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return dhav1w_hw_gait_ppo_runner_cfg(2)


def dhav1w_hw_gait_skim_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return dhav1w_hw_gait_ppo_runner_cfg(3)
