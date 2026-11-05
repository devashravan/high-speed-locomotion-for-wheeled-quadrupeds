"""dhav1w VPIES env: the high-speed phase1 env plus what the VPIES actor needs.

Builds on :func:`.phase1_highspeed_env_cfg.dhav1w_phase1_highspeed_env_cfg`
and changes ONLY observations; rewards, terrain, curriculum, commands, events
and the critic are untouched, so any difference against the base task comes
from the policy architecture.

1. Actor history 6 -> 50 frames (VPIES W_l = 50 = 1.0 s at 50 Hz). The 60-d
   frame and its TERM-MAJOR, oldest-first layout are unchanged; deploy.yaml
   records ``history_size: 50`` from this group.
2. ``vel_target`` group: base linear velocity, noise-free, the velocity
   estimator's training target. It is ``root_link_lin_vel_b`` (base-link
   origin, base frame, m/s), the exact quantity every tracking reward reads.
   Training only: it feeds neither the actor nor deploy.yaml.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg

VPIES_HISTORY_LONG = 50

_OBS_CLIP = (-100.0, 100.0)  # repo-wide obs bound, see env_cfgs.py


def dhav1w_vpies_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)

    cfg.observations["actor"].history_length = VPIES_HISTORY_LONG

    cfg.observations["vel_target"] = ObservationGroupCfg(
        terms={"base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel, clip=_OBS_CLIP)},
        concatenate_terms=True,
        enable_corruption=False,
    )
    return cfg
