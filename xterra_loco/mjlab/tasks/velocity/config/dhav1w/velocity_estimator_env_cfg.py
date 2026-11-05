"""dhav1w velocity-estimator env: the high-speed phase1 env plus the estimator's label.

Builds on :func:`.phase1_highspeed_env_cfg.dhav1w_phase1_highspeed_env_cfg`
and changes ONLY observations; rewards, terrain, curriculum, commands, events,
the actor group and the critic are untouched, so any difference against the
base task comes from the policy architecture.

``estimator_target`` group: true body-frame linear velocity from the IMU
velocimeter (``robot/imu_lin_vel``), noise-free. It is the velocity
estimator's training label (``VelocityEstimatorModelCfg.estimator_target_group``).
Training only: it feeds neither the actor nor deploy.yaml.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg


def dhav1w_velocity_estimator_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)

    cfg.observations["estimator_target"] = ObservationGroupCfg(
        terms={
            "base_lin_vel": ObservationTermCfg(
                func=envs_mdp.builtin_sensor,
                params={"sensor_name": "robot/imu_lin_vel"},
                clip=(-100.0, 100.0),
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    return cfg
