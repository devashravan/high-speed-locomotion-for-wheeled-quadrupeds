"""SprintTrotStrideLegClearFlyTrotRsiStableFastRefLight: RsiStableFast with half
the pull toward the trajectory optimisation's (TO) flying trot.

Why (2026-11-23 probes):

* The reference cannot be run in the sim, even by an ideal controller. The
  stage's own reference (``to_rsi_reference``, ``runs/to_speedcap`` v6, mu 0.8),
  started exactly on it at 6 m/s (flat, no DR, mu 0.8), driven with the TO's own
  joint torques as feedforward plus the joint PD on the reference, every 5 ms,
  no delay: -1.45 m/s after one cycle (0.52 s), -2.47 m/s after two, pitch error
  12 deg. The hip-abduction-limited variant (``runs/to_hipfric``) is the same:
  -1.27 m/s per cycle. The same targets written as a policy could (position
  targets at 50 Hz) are no better: -1.37 m/s.
* Two reasons found: the TO assumes pure rolling, but the wheel geoms carry
  MuJoCo rolling friction 0.01 m (``dhav1w.xml``; a torque 0.01 Fz against the
  spin, 2.6 N.m at the TO's 260 N peak, more than the wheel motor has left near
  40 rad/s). Removing it cut the first-cycle loss by about a third, not to zero.
  And the TO sits on the motor limits with no margin (calf and wheel at 100 %
  of their torque-speed curve), so any tracking error loses torque.
* model_39300 does not follow it either: contact timing against the reference
  ~0.5-0.65 (about chance), joint_ref kernel 0.2-0.45, stride period 0.28 s
  against the TO's 0.52 s. Raising the imitation share did not buy speed
  (RsiImit, joint_ref x3: model_43200 ~5.4 m/s at a 6 m/s ask, like 39300) and
  the stronger HipRef references cost 0.8-1.7 s in the 100 m dash and 2-5
  scenario passes.

Changes vs RsiStableFast (everything else, including its stability, latency
and tracking-weight changes, is kept):

  ``sprint_joint_ref``         4.0 -> ``JOINT_REF_WEIGHT``
  ``sprint_stride_period_to``  0.5 -> ``STRIDE_PERIOD_WEIGHT``

Kept on purpose:

  RSI starts (``commands["rsi"]``): the start state matches the reference
  exactly (stance wheels at -0.1 mm, slip 0.003 m/s, base error 0) and every
  policy survives it, so it still puts the robot into 5-7.5 m/s states.
  ``sprint_pitch``: a posture term (small nose-up targets), which StableFast's
  ``accel_pitch`` and ``roll_attitude`` work with.

Halved, not removed: model_39300 was trained with them, so the change stays
small on a resume, and the trot's swing shape keeps some guidance besides
``stride_stroke_length`` / ``diagonal_swing``.

Actor observations, actions, network and deploy contract unchanged: model_39300
resumes.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_h12_env_cfg,
)

JOINT_REF_WEIGHT = 2.0  # (was 4.0)
STRIDE_PERIOD_WEIGHT = 0.25  # (was 0.5)


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_ref_light_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_h12_env_cfg(play=play)
    R = cfg.rewards
    R["sprint_joint_ref"].weight = JOINT_REF_WEIGHT
    R["sprint_stride_period_to"].weight = STRIDE_PERIOD_WEIGHT
    return cfg
