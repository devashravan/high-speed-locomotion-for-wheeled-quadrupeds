"""dhav1w ``highspeed_stride3_gait_sprint10_robust3_payload_head`` env (Run 1,
20 Nov): Robust3's env with ONE addition, the payload head's training label.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust3PayloadHead-Dhav1w-Phase3``
with ``highspeed_stride3_gait_sprint10_robust3_payload_head_rl_cfg.py``
(``PayloadEstimatorMLPModel``: the velocity estimator also predicts the
payload). Builds on
:func:`.highspeed_stride3_gait_sprint10_robust3_env_cfg.dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg`.

The ``estimator_target`` group (the estimator's supervised label, read by no
policy or critic network) gets a ``payload`` term after ``base_lin_vel``:
``payload_estimator_label``, the added mass / 10 kg and the whole robot's COM
shift x / y / 7 cm, as placed by Robust3's ``payload`` and ``lane_payload``
events (``payload_whole_body_com``). Rewards, terrain, commands, events,
curricula, terminations, the actor and critic groups, actuators and the deploy
contract are Robust3's.

Question (repo ``docs/doc.md`` section 60): the probe found the payload in the
actor's inputs, yet Robust3 turns off a straight line under a 10 kg
off-centre load (group C). Does an explicit payload estimate change that?
Read by ``scripts/mjlab/payload_steer_test.py`` (estimate / true / zero).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import observations as xobs

from .highspeed_stride3_gait_sprint10_robust3_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg

PAYLOAD_MASS_NORM = 10.0  # kg
PAYLOAD_COM_NORM = 0.07   # m


def dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg(play=play)
    target = cfg.observations["estimator_target"]
    assert list(target.terms) == ["base_lin_vel"], list(target.terms)
    target.terms["payload"] = ObservationTermCfg(
        func=xobs.payload_estimator_label,
        params={"mass_norm": PAYLOAD_MASS_NORM, "com_norm": PAYLOAD_COM_NORM},
    )
    return cfg
