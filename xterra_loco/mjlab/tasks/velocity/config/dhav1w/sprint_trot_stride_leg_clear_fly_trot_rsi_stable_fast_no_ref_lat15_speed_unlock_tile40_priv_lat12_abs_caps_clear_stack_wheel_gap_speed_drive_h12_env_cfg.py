"""...Tile40PrivLat12AbsCapsClearStackWheelGapSpeedDrive: every M.25 change (``csw_both``) plus the M.27 drive
posture terms (:func:`apply_drive`: thigh sweep, stance knee extension, stance wheel push). Resumes Clear
``model_6800`` (queue name ``csw_drive``). Compare with ``csw_both`` for what the drive terms add on top of
everything, and ``only_drive`` against ``clear_cont`` for the terms alone.

The drive terms join the base's wheel ramp (all ramp in together over its 300 updates). The base's wheel limits
(target 39, band 37-40 rad/s, idle stance spin) and the drive terms point the same way: a stance wheel turning
slower than its top band, with torque left, pushed back by a thigh-driven sweep.

Front landing band (:func:`apply_reach_band`, sweep of 2026-11-26): csw_both pays the front axle landing ahead of the
hip up to 12 cm (``front_touchdown_reach``). On the same robot, rith-run's S3 landed 7.5 cm ahead and the front wheel's
load turned the leg forward against the thigh's sweep and pitched the body nose-up ("a 450 N stance load stalls the
sweep if the wheel is more than ~4-5 cm ahead of the hip"); moving it to 5.8 cm gained 0.34 m/s, then 4.1 cm. A6 gained
speed landing at +6 cm. So the pay now ends at ``REACH_FULL`` +5 cm, and ``front_touchdown_overreach``
(``OVERREACH_WEIGHT`` -3, the same function) charges landings from ``OVERREACH_FROM`` +7 cm, fully at +12 cm. A landing
at 5-7 cm earns the full +3; one at 12 cm nets 0. Ramped in with the other new terms.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_drive_h12_env_cfg import apply_drive
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_h12_env_cfg,
)


REACH_FULL = 0.05  # [m] front_touchdown_reach pays 0 at the hip .. 1 here (was 0.12)
OVERREACH_FROM, OVERREACH_FULL = 0.07, 0.12  # [m]
OVERREACH_WEIGHT = -3.0


def apply_reach_band(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Front landing paid up to +5 cm ahead of the hip and charged beyond +7 cm."""
    R = cfg.rewards
    r = R["front_touchdown_reach"]
    assert r.params["x_hi"] == 0.12 and "front_touchdown_overreach" not in R
    r.params = {**r.params, "x_hi": REACH_FULL}
    R["front_touchdown_overreach"] = RewardTermCfg(
        func=r.func, weight=OVERREACH_WEIGHT, params={**r.params, "x_lo": OVERREACH_FROM, "x_hi": OVERREACH_FULL},
    )
    if not play:
        t = cfg.curriculum["wheel_headroom_ramp"]
        t.params = {**t.params, "terms": (*t.params["terms"], "front_touchdown_overreach")}
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_drive_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_reach_band(apply_drive(dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_h12_env_cfg(play=play), play), play)
