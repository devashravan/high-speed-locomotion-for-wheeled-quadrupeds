"""SprintTrotStrideLegClearFlyTrotRsiImitH12Phase: RsiImit with a training
target for the actor's gait-phase estimator, at the 12-frame history.

Why: RsiImitH30Phase gave the actor a whole reference stride of history (30
frames) so it could see its gait phase. ``phase_learnability_probe.py`` on the
Rsi run's model_39300 (``analysis/phase_learnability_39300.txt``) found the
phase already recoverable from 12 frames and 30 frames no better: contact
accuracy 0.97 (12) vs 0.96 (30) and time-since-touchdown error 0.04 s for both
in flat sprints at 5.0-6.5 m/s; on the training env 0.94 / 0.92 and 0.11 s.
So this task keeps the deploy contract's 12 frames and adds only the explicit
phase signal:

* ``observations["phase_target"]`` (:func:`mdp.gait_phase_target`): per leg,
  wheel contact and the time since its last touchdown (``/ PHASE_TAU_MAX``),
  the stride clock the joint- and trunk-reference rewards are phased by. It is
  only the regression target of the actor's phase estimator
  (``MoeActorCfg.phase_hidden_dims``, rl cfg ``moe_fly_trot_explore_h12_phase``);
  no actor or critic group reads it.

Actor observations and history are RsiImit's, so ``deploy.yaml`` is unchanged;
the actor network gains the phase estimator and 8 head input columns.
Everything else is RsiImit, so the Rsi run's model_39300 resumes, the head's
new columns at zero weight, policy unchanged (``rl/history_widen.py``).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity import mdp

from .env_cfgs import AXLE_SITES
from .sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_env_cfg,
)

PHASE_TAU_MAX = 0.75  # [s] time-since-touchdown scale: the longest reference period is 0.67 s (5.0 m/s, 0 kg)


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_phase_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_env_cfg(play=play)
    return apply_phase_target(cfg)


def apply_phase_target(cfg: ManagerBasedRlEnvCfg, tau_max: float = PHASE_TAU_MAX) -> ManagerBasedRlEnvCfg:
    """Add the ``phase_target`` group (per-leg contact, time since touchdown
    scaled by ``tau_max`` [s]) to any env cfg; the actor is left as it is."""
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
