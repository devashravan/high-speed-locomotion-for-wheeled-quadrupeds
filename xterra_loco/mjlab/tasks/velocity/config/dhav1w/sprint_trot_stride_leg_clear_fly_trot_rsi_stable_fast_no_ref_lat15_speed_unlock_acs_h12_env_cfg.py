"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockAcs:
SpeedUnlock with adaptive command scheduling (ACS) on half of the sprint lane.
Trained side by side with SpeedUnlock to measure what ACS adds.

Why (2026-11-23): Tao et al. 2026 (arXiv 2609.13289, BlackPanther2, 12.4 m/s
in sim) draw each new forward command within +-1 m/s of the robot's current
speed. In their ablation uniform sampling reached 11.0 m/s with 45 % more
pitch / roll rate, and their baseline pitched forward while accelerating. We
measured the same: higher commands made our policies slower (36899 4.86 ->
4.68 m/s at cmd 6.0 -> 6.5, 37898 4.44 -> 4.17 at 5.5 -> 6.5), and 39300
pitched +11-12 deg ~2 s into every 0 -> 6.3 m/s step. Our sprint lane draws
U[3.5, cap + 1.0] every 4.5 s whatever the robot's speed, so gaps of several
m/s between command and speed are routine.

Change vs SpeedUnlock: ``commands["twist"]``

* ``sprint_acs_frac`` ``ACS_FRAC`` of the sprint envs get ``vx + U[-ACS_DELTA,
  +ACS_DELTA]`` (fresh episodes from rest), clipped to [0, cap + 1.0];
* those envs resample every ``ACS_RESAMPLE_S`` instead of 4.5 s, so a climb
  0 -> 6 m/s takes ~12 s of a ~28 s episode instead of ~27 s.

The other half of the sprint lane keeps the step commands: the dash starts
from standing (README section 8) and our sweep steps 0 -> 6.3 m/s, so a policy
trained only on +-1 m/s gaps would meet an unseen command gap at evaluation.
Speed-exam envs are not sprint envs and are untouched. Actor observations,
actions, network and deploy contract unchanged.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg,
)

ACS_FRAC = 0.5
ACS_DELTA = 1.0
ACS_RESAMPLE_S = 2.0


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_acs_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg(play=play)
    twist = cfg.commands["twist"]
    twist.sprint_acs_frac = ACS_FRAC
    twist.acs_delta = ACS_DELTA
    twist.acs_resample_s = ACS_RESAMPLE_S
    return cfg
