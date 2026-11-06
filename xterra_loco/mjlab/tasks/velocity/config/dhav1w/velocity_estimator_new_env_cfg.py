"""``new_env_cfg`` plus the velocity estimator's training label.

Builds on :func:`.new_env_cfg.dhav1w_new_env_cfg` and adds ONLY the
``estimator_target`` obs group, the same group ``velocity_estimator_env_cfg.py``
adds to the phase1 high-speed env: true body-frame linear velocity from the IMU
velocimeter, noise-free. It is the estimator's MSE label; it feeds neither the
actor, the gate, the critic nor deploy.yaml. Rewards, terrain, curriculum,
commands, events, the actor and the critic groups are untouched.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

from .new_env_cfg import dhav1w_new_env_cfg


def dhav1w_velocity_estimator_new_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_new_env_cfg(play=play)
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
