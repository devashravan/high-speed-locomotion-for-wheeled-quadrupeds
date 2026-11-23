"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockCapRestoreAcs:
SpeedUnlockCapRestore with SpeedUnlockAcs's adaptive command scheduling.

Why (2026-11-24): on the same start (model_36899) and the same 2000
iterations, ACS beat plain SpeedUnlock on every line of the measured-motor
sweep (38898: 99 vs 95 of 114, falls 3 vs 6, flat dash 20.14 vs 20.80 s,
no 2.4 m/s rolling stall under a 15-25 kg rear payload). Both runs used the
loose cap bars that CapRestore reverts, so this task measures ACS on
model_36899's bars.

Change vs SpeedUnlockCapRestore: ``commands["twist"]`` takes the ACS fields of
SpeedUnlockAcs (``sprint_acs_frac``, ``acs_delta``, ``acs_resample_s``). The
speed-exam envs that set the cap are not sprint envs, so ACS does not touch
the cap exam. Actor observations, actions, network and deploy contract
unchanged.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_acs_h12_env_cfg import (
    ACS_DELTA,
    ACS_FRAC,
    ACS_RESAMPLE_S,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_h12_env_cfg,
)


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_h12_env_cfg(
        play=play
    )
    twist = cfg.commands["twist"]
    twist.sprint_acs_frac = ACS_FRAC
    twist.acs_delta = ACS_DELTA
    twist.acs_resample_s = ACS_RESAMPLE_S
    return cfg
