"""SprintTrotRefScratchH30Phase: RsiWideH30Phase for a run from scratch, with
the critic inputs that no resume or warm start could add (loading is strict).

Everything the policy is trained on is RsiWideH30Phase
(``sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h30_phase_env_cfg``): the same
terrain and speed curricula (fleet cap 0.5 -> 7.5 m/s, per-column caps), the
same rewards, the wide trajectory-optimisation references from 4.0 m/s and the
reference / rolling starts, which follow the caps (rolling starts at the cap
while the fleet is below 4.0 m/s, gait starts only once a column reaches it).
Below 4.0 m/s nothing imitates a reference: the rolling and early-trot rewards
of the lineage hold (flight, air dwell and contact-cycle charges in full, the
diagonal-swing pay fading in from 3.2 m/s), which kept model_39300 on its
wheels at 2.5 and 3.0 m/s commands.

Added to the critic only (privileged; the actor and the deploy contract are
RsiWideH30Phase's):

* ``payload`` (8): applied payload mass, system mass, system COM and principal
  moments (:func:`mdp.payload_system_privileged`); the 0 / 10-15 kg payload with
  a +-7 cm COM shift changes the value of a state the critic otherwise cannot
  tell apart.
* ``wheel_friction`` (4): each wheel's sliding friction (0.25-1.5 on the hard
  rows, changed mid-episode by ``friction_change``).
* ``external_wrench`` (6): the push / yaw-moment force and torque on the trunk
  in its frame (200-300 N pushes, +-1.5 N m).
* ``gait_phase`` (8): per-leg contact and time since touchdown (the actor's
  phase-estimator target), the phase input DeepMimic's critic gets.

These are the environment parameters of the privileged-critic setups (RMA,
Kumar et al. 2021; asymmetric actor-critic, Pinto et al. 2018). The RL cfg
(``moe_ref_scratch_h30_phase_rl_cfg.py``) normalises the critic's inputs and
keeps the MoE's high expert a copy of the low one until the fast regime appears.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity import mdp

from .env_cfgs import AXLE_SITES
from .sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h30_phase_env_cfg import (
    PHASE_TAU_MAX,
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h30_phase_env_cfg,
)

WHEEL_GEOMS = ("FL_wheel_collision", "FR_wheel_collision", "RL_wheel_collision", "RR_wheel_collision")
CRITIC_PRIVILEGED = ("payload", "wheel_friction", "external_wrench", "gait_phase")


def dhav1w_sprint_trot_ref_scratch_h30_phase_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h30_phase_env_cfg(play=play)
    if "foot_friction" in cfg.events:  # not in play
        friction_geoms = cfg.events["foot_friction"].params["asset_cfg"].geom_names
        assert tuple(friction_geoms) == WHEEL_GEOMS, friction_geoms
    terms = cfg.observations["critic"].terms
    assert not set(CRITIC_PRIVILEGED) & set(terms), sorted(terms)
    terms["payload"] = ObservationTermCfg(
        func=mdp.payload_system_privileged,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("base",))},
    )
    terms["wheel_friction"] = ObservationTermCfg(
        func=mdp.wheel_friction_privileged,
        params={"asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOMS, preserve_order=True)},
    )
    terms["external_wrench"] = ObservationTermCfg(
        func=mdp.base_external_wrench_privileged,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("base",))},
    )
    terms["gait_phase"] = ObservationTermCfg(
        func=mdp.gait_phase_target,
        params={
            "sensor_name": "wheels_ground_contact",
            "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
            "tau_max": PHASE_TAU_MAX,
        },
    )
    return cfg
