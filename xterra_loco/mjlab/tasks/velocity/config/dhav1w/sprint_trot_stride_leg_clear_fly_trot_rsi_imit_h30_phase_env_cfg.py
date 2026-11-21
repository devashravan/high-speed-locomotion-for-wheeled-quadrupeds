"""SprintTrotStrideLegClearFlyTrotRsiImitH30Phase: RsiImit with a 30-frame
actor history and a training target for the actor's gait-phase estimator.

Why: DeepMimic (Peng et al. 2018) gives the policy a phase variable; ours is
blind under the deploy contract and has no clock, so a leg's place in the
reference stride (``sprint_joint_ref_to``: time since that leg's touchdown over
the reference period) is computed in the reward but never seen by the actor.
On the Rsi run the policy started ON the flying trot and left it within ~1 s.
Two contract-safe changes give it the phase instead:

* Actor history 12 -> ``ACTOR_HISTORY_LEN`` = 30 frames (0.24 -> 0.60 s). The
  speed-capped trajectory optimisation's stride is 0.57 / 0.52 / 0.48 s at
  5.5 / 6.0 / 6.5 m/s (0 kg), so the actor now sees a whole reference stride;
  at 12 frames it saw less than half of one. History length is the one actor
  setting CLAUDE.md 4.1 leaves free; ``deploy.yaml`` records ``history_size``
  30 and the hardware controller must stack 30 frames.
* ``observations["phase_target"]`` (:func:`mdp.gait_phase_target`): per leg,
  wheel contact and the time since its last touchdown (``/ PHASE_TAU_MAX``),
  the stride clock the joint- and trunk-reference rewards are phased by. It is
  only the regression target of the actor's phase estimator
  (``MoeActorCfg.phase_hidden_dims``, rl cfg ``moe_fly_trot_explore_h30_phase``);
  no actor or critic group reads it.

Everything else is RsiImit (rewards, RSI, commands, terrain, events), so the
Rsi run's model_39300 resumes: its 12-frame actor is widened at load with the
policy unchanged (``rl/history_widen.py``).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity import mdp

from .env_cfgs import AXLE_SITES
from .sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_env_cfg,
)

ACTOR_HISTORY_LEN = 30  # frames (was 12): 0.60 s at 50 Hz, one reference stride at >= 5.5 m/s
PHASE_TAU_MAX = 0.75  # [s] time-since-touchdown scale: the longest reference period is 0.67 s (5.0 m/s, 0 kg)


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h30_phase_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_env_cfg(play=play)
    return apply_h30_phase(cfg)


def apply_h30_phase(cfg: ManagerBasedRlEnvCfg, tau_max: float = PHASE_TAU_MAX) -> ManagerBasedRlEnvCfg:
    """The two changes of this task on any env cfg: 30-frame actor history and
    the ``phase_target`` group (time since touchdown scaled by ``tau_max`` [s])."""
    cfg.observations["actor"].history_length = ACTOR_HISTORY_LEN
    cfg.observations["phase_target"] = ObservationGroupCfg(
        terms={
            "gait_phase": ObservationTermCfg(
                func=mdp.gait_phase_target,
                params={
                    "sensor_name": "wheels_ground_contact",
                    "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
                    "tau_max": tau_max,
                },
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    return cfg
