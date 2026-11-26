"""...Tile40PrivLat12AbsCapsClearStackWheelGapSpeedDrive: every M.25 change (``csw_both``) plus the M.27 drive
posture terms (:func:`apply_drive`: thigh sweep, stance knee extension, stance wheel push). Resumes Clear
``model_6800`` (queue name ``csw_drive``). Compare with ``csw_both`` for what the drive terms add on top of
everything, and ``only_drive`` against ``clear_cont`` for the terms alone.

The drive terms join the base's wheel ramp (all ramp in together over its 300 updates). The base's wheel limits
(target 39, band 37-40 rad/s, idle stance spin) and the drive terms point the same way: a stance wheel turning
slower than its top band, with torque left, pushed back by a thigh-driven sweep.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_drive_h12_env_cfg import apply_drive
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_h12_env_cfg,
)


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_drive_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_drive(dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_h12_env_cfg(play=play), play)
