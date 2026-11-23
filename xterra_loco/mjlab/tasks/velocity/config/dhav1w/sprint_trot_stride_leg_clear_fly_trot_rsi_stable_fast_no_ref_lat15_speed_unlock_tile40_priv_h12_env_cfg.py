"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40Priv:
SpeedUnlockTile40 with the randomised environment parameters in the critic, for
a run from scratch.

Why (2026-11-23): SpeedUnlock randomises, every episode, a 0 / 10-15 kg payload
with a +-7 cm COM shift (``payload``), each wheel's friction 0.25-1.5, also
mid-episode (``foot_friction``, ``friction_change``), and 200-300 N pushes plus
a constant yaw moment (``push_force``, ``yaw_moment``). Its 414-input critic
sees none of them, so it cannot tell a loaded robot on ice from an empty one on
grip and averages their returns: a noisier value and noisier advantages. These
inputs are the environment parameters of the privileged-critic setups (RMA,
Kumar et al. 2021; asymmetric actor-critic, Pinto et al. 2018). The same terms
trained in RefScratchExplore (``sprint_trot_ref_scratch_h30_phase_env_cfg``);
its ``gait_phase`` is left out here, as the critic already gets
``foot_contact`` and ``foot_air_time``.

Added to the critic only (``CRITIC_PRIVILEGED``, 18 inputs: 414 -> 432):

* ``payload`` (8): base payload mass, system mass, base COM and principal
  moments, off the randomised model (:func:`mdp.payload_system_privileged`).
* ``wheel_friction`` (4): each wheel's sliding friction.
* ``external_wrench`` (6): push force and yaw moment on the trunk, in its frame.

The critic input changes, so no checkpoint resumes or warm-starts onto this
task (loading is strict): train from scratch. Actor, actions, rewards,
commands, curricula and the deploy contract are SpeedUnlockTile40's.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity import mdp

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_h12_env_cfg,
)

WHEEL_GEOMS = ("FL_wheel_collision", "FR_wheel_collision", "RL_wheel_collision", "RR_wheel_collision")
CRITIC_PRIVILEGED = ("payload", "wheel_friction", "external_wrench")


def add_privileged_critic(cfg: ManagerBasedRlEnvCfg) -> None:
    """Append ``CRITIC_PRIVILEGED`` to the critic group (actor untouched)."""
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


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_h12_env_cfg(play=play)
    add_privileged_critic(cfg)
    return cfg
