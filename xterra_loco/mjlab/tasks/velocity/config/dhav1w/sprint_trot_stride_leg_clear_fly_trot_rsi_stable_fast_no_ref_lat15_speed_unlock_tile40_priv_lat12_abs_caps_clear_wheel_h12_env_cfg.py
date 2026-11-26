"""...Tile40PrivLat12AbsCapsClearWheel: Clear with ONE change of M.25: the wheel drive headroom costs (base change 3: target 39, speed band 37-40 rad/s, idle stance spin, torque at speed), ramped in.

A single-change stage of M.25 (MOE_IMPLEMENTATION_REPORT.md, M.26): it resumes Clear ``model_6800`` like the
combined stages and is compared with ``clear_cont`` (Clear itself resumed the same way), so its sweep difference
is this change alone. The change is applied by the same ``apply_*`` function the combined stages use, so it is
exactly what that part of ``csw`` / ``csw_both`` trains with. Queue name ``only_wheel``.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_h12_env_cfg import apply_wheel_headroom
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg,
)


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_wheel_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_wheel_headroom(dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg(play=play), play)
