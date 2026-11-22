"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRef: RsiStableFast without the
pull toward the trajectory optimisation's (TO) flying trot, meant to resume
model_36899 (HwSafe), the last checkpoint trained without any TO term.

Why (2026-11-23):

* The TO trot cannot be run in the sim, even by an ideal controller. Started
  exactly on the stage's reference (``to_rsi_reference``, ``runs/to_speedcap``
  v6, mu 0.8) at 6 m/s on flat ground, with the TO's own joint torques as
  feedforward plus the joint PD on the reference every 5 ms, no delay: -1.45 m/s
  after one cycle (0.52 s), -2.47 m/s after two. The hip-abduction-limited
  variant (``runs/to_hipfric``) loses 1.27 m/s per cycle, and the same targets
  written as a policy could (position targets at 50 Hz) 1.37 m/s. The TO
  assumes pure rolling (the wheel geoms carry MuJoCo rolling friction 0.01 m)
  and runs the calf and wheel at 100 % of their torque-speed curve.
* Lineage (scenario sweep at vx 5.5, of 114; flat 100 m dash; peak tilt):

  =====  ==========================================  =======  =======  =====
  ckpt   stage (what it added)                       sweep    dash     tilt
  =====  ==========================================  =======  =======  =====
  35900  LegClear                                     92      19.29 s  12.4
  36899  HwSafe: calf/wheel over-no-load, calf         105      20.09 s  18.8
         overrun -10 -> -80
  38600  LongFlightPitch: TO period / flight / knee    104      20.00 s  13.8
         / pitch
  39300  Rsi: TO joint reference + RSI                102-103  19.88 s  11-12
  =====  ==========================================  =======  =======  =====

  All of the robustness gain over 35900 came with HwSafe (E terrain 9 -> 16/18,
  A 2 -> 4/4). The TO terms after it gave no robustness (H 3/9 -> 0-2/9) and
  +-0.2 s of dash. 35900's extra speed partly came from the rear calf passing its
  straight stop at push-off, which HwSafe's limits (kept) take away, so a resume
  of 35900 here would first re-learn what 36899 already holds.

Changes vs RsiStableFast (its roll, accel-pitch, stance-width, payload-corner,
latency-curriculum, tracking-weight and torque-relaxation changes are kept):

  ``sprint_joint_ref``, ``sprint_stride_period_to``: removed (TO imitation).
  ``commands["rsi"].prob``: 0 (no starts on the TO trot; the command stays so
  the terms that read its stride seed keep working).

Kept on purpose:

  HwSafe's ``calf_limit_overrun`` / ``calf_over_no_load`` / ``wheel_over_no_load``
  (the robustness gain, and hardware safety).
  ``sprint_pitch``: its targets come from the TO, but it acts as a posture term
  (a few degrees nose-up at sprint). Added with LongFlightPitch, it cut the dash
  tilt 18.8 -> 13.8 deg at no cost in speed (20.09 -> 20.00 s) or sweep (105 ->
  104), and it works with StableFast's ``accel_pitch``.

Actor observations, actions, network, critic and deploy contract unchanged:
model_36899, model_38600, model_39300 and model_35900 all resume.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_h12_env_cfg,
)

TO_IMITATION_TERMS = ("sprint_joint_ref", "sprint_stride_period_to")


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_h12_env_cfg(play=play)
    for name in TO_IMITATION_TERMS:
        cfg.rewards.pop(name)
    cfg.commands["rsi"].prob = 0.0
    return cfg
