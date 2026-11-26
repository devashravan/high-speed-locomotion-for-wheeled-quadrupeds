"""...Tile40PrivLat12AbsCapsClearStride: Clear with ONE change of M.25: the Speed stage's stride terms alone (front reach, swing braking work, touchdown rim match, stance wheel headroom, sprint smoothness relax), without its clearance guard and axis-gated standstill.

A single-change stage of M.25 (MOE_IMPLEMENTATION_REPORT.md, M.26): it resumes Clear ``model_6800`` like the
combined stages and is compared with ``clear_cont`` (Clear itself resumed the same way), so its sweep difference
is this change alone. The change is applied by the same ``apply_*`` function the combined stages use, so it is
exactly what that part of ``csw`` / ``csw_both`` trains with. Queue name ``only_stride``.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_h12_env_cfg import apply_stride
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg,
)


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stride_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_stride(dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg(play=play))
