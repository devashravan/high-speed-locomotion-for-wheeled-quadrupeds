"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockCapRestore:
SpeedUnlock with the speed-cap bars model_36899 (HwSafe) was trained with.

Why (2026-11-24): SpeedUnlock raised the cap while the at-cap error was below
an absolute 0.7 m/s and lowered it only above 1.0 m/s, up to 0.5 m/s below its
best. The cap then sat at 5.8 m/s with 0.76-0.92 m/s of at-cap error for 1700
iterations, so the policy was asked ~0.8 m/s above what it held. On xTerra's
measured leg-motor curve (114-run scenario sweep, vx 5.5) both runs on these
bars fell behind their start, model_36899 (105/114, flat dash 19.98 s):
SpeedUnlock 38898 95/114 (20.80 s), SpeedUnlockAcs 38898 99/114 (20.14 s), with
front-rear same-side wheel clashes up from 6 to 26 / 19 hits per sweep.

Change vs SpeedUnlock: ``curriculum["speed_levels"]`` takes HwSafe's bars
(``CAP_UP_ERR`` / ``CAP_UP_FRAC``: raise only while the at-cap error is below
max(0.35, 0.10 x cap); ``CAP_DOWN_ERR`` / ``CAP_DOWN_FRAC``: lower above
max(0.5, 0.14 x cap); ``CAP_MAX_DROP``: never more than 0.2 m/s below the best
cap). On a resume the best cap starts at the restored cap
(``reset_best_on_resume``, 2026-11-24): model_36899 carries cap 5.8 with best
6.2, which put the 0.2 m/s floor at 6.0, so run 2026-11-24_00-27-32 had its
cap lifted 5.8 -> 6.0 by the first exam and pinned there with 0.97-1.09 m/s of
at-cap error against the 0.84 m/s lowering bar. Everything else of SpeedUnlock stays (measured leg motors, latency,
relaxed terms, ``touchdown_rim_match``). Actor observations, actions, network
and deploy contract unchanged.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg,
)

# model_36899's (SprintTrotStrideLegClearHwSafe) speed-cap bars
CAP_UP_ERR = 0.35
CAP_UP_FRAC = 0.1
CAP_DOWN_ERR = 0.5
CAP_DOWN_FRAC = 0.14
CAP_MAX_DROP = 0.2


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg(play=play)
    if cfg.curriculum is not None and "speed_levels" in cfg.curriculum:
        cfg.curriculum["speed_levels"].params.update(
            max_abs_err_up=CAP_UP_ERR, max_abs_err_up_frac=CAP_UP_FRAC,
            max_abs_err_down=CAP_DOWN_ERR, max_abs_err_down_frac=CAP_DOWN_FRAC,
            max_drop_below_best=CAP_MAX_DROP,
            reset_best_on_resume=True,
        )
    return cfg
