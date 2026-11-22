"""SprintTrotRefScratchHipRefRowCapsH30Phase: RefScratchRowCaps with the
reference within the hip-abduction motor and training friction.

Changes vs RefScratchRowCapsH30Phase (``sprint_trot_ref_scratch_row_caps_h30_phase_env_cfg``):

* The reference starts, the joint, trunk and stride-period references and the
  ``sprint_pitch`` target read ``to_rsi_reference_hip.py``
  (:func:`.sprint_trot_stride_leg_clear_fly_trot_rsi_hip_ref_row_caps_h12_env_cfg.apply_to_reference`;
  why there). In the RefScratchRowCapsSettle run (2026-11-22_04-43-37) the
  flat cap sat at 4.7-5.2 m/s from iteration ~7800 to 14100, with the at-cap
  error at 0.45-0.68 m/s against the 0.5 a raise needs at 5 m/s, the mean
  sprint-lane speed at 3.3 m/s (the 43200 line: 3.9 at a 6.1 cap) and
  ``sprint_joint_ref`` paying 1.1-1.3 of its 12 per episode while imitating
  the mu 0.8 reference with no hip-abduction limit.

Rewards and reference starts only: actor, critic, curricula and deploy
contract are RefScratchRowCaps's, so its checkpoints resume as they are.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from . import to_rsi_reference_hip as ref
from .sprint_trot_ref_scratch_row_caps_h30_phase_env_cfg import dhav1w_sprint_trot_ref_scratch_row_caps_h30_phase_env_cfg
from .sprint_trot_stride_leg_clear_fly_trot_rsi_hip_ref_row_caps_h12_env_cfg import apply_to_reference


def dhav1w_sprint_trot_ref_scratch_hip_ref_row_caps_h30_phase_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_ref_scratch_row_caps_h30_phase_env_cfg(play=play)
    apply_to_reference(cfg, ref)
    return cfg
