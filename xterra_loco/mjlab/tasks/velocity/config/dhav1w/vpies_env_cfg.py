"""dhav1w VPIES env: the high-speed phase1 env plus what the VPIES actor needs.

Derives from :func:`.phase1_highspeed_env_cfg.dhav1w_phase1_highspeed_env_cfg`
and changes ONLY observations; rewards, terrain, curriculum, commands, events
and the critic are untouched, so any difference against the base task comes
from the policy architecture.

1. Actor history 6 -> 50 frames (VPIES W_l = 50 = 1.0 s at 50 Hz). The 60-d
   frame and its TERM-MAJOR, oldest-first layout are unchanged; deploy.yaml
   records ``history_size: 50`` from this group.
2. ``vel_target`` group: base linear velocity, noise-free. It is
   ``root_link_lin_vel_b`` (base-link origin, base frame, m/s) -- the exact
   quantity every tracking reward reads. NOT the critic's ``base_lin_vel``,
   which is the IMU-site velocimeter scaled x2.
3. ``scaffold`` group: privileged input x_t of the variational scaffold,
   noise-free, the same sensors the critic already reads:
   ``height_scan`` (187 rays, frame-major ray order, metres; misses ->
   sensor max_distance) and, for ``scaffold_input="scan_contacts"``, the four
   wheel contact forces (12, mjlab's sign*log1p(|F|) compression).

All groups are computed in the same observation-manager call after the same
physics step, so o_t, x_t and v_t are time-aligned. Only the ``actor`` group
reaches deploy.yaml; ``vel_target`` and ``scaffold`` are training-only.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.tasks.velocity import mdp

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg

VPIES_HISTORY_LONG = 50

SCAFFOLD_INPUTS = ("scan", "scan_contacts")

_OBS_CLIP = (-100.0, 100.0)  # repo-wide obs bound, see env_cfgs.py


def dhav1w_vpies_env_cfg(play: bool = False, scaffold_input: str = "scan_contacts") -> ManagerBasedRlEnvCfg:
    if scaffold_input not in SCAFFOLD_INPUTS:
        raise ValueError(f"scaffold_input must be one of {SCAFFOLD_INPUTS}, got {scaffold_input!r}")
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)

    cfg.observations["actor"].history_length = VPIES_HISTORY_LONG

    cfg.observations["vel_target"] = ObservationGroupCfg(
        terms={"base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel, clip=_OBS_CLIP)},
        concatenate_terms=True,
        enable_corruption=False,
    )

    scaffold_terms = {
        "height_scan": ObservationTermCfg(
            func=envs_mdp.height_scan,
            params={"sensor_name": "terrain_scan"},
            clip=_OBS_CLIP,
        ),
    }
    if scaffold_input == "scan_contacts":
        scaffold_terms["wheel_contact_forces"] = ObservationTermCfg(
            func=mdp.foot_contact_forces,
            params={"sensor_name": "wheels_ground_contact"},
            clip=_OBS_CLIP,
        )
    cfg.observations["scaffold"] = ObservationGroupCfg(
        terms=scaffold_terms,
        concatenate_terms=True,
        enable_corruption=False,
    )
    return cfg
