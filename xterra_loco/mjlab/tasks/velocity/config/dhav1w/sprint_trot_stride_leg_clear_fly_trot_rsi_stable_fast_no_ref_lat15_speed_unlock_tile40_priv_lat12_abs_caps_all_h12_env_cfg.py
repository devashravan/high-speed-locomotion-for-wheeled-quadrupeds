"""...Tile40PrivLat12AbsCapsAll: stages 2, 3 and 4 of the report's plan on the AbsCapsCeil env, together.

Stage 5 (MOE_IMPLEMENTATION_REPORT.md, M.22). The env changes of Clear (self-collision termination), Success
(collision-aware cap exams, frozen fleet cap) and Robust (more stacked disturbances, per-axis standstill penalty)
are applied one after another through their ``apply_*`` helpers, so each is exactly what its own stage trains
with; the RL config is the WheelMean one (stage 1), so the five stages differ from the Settle line by one change each
and the last one by all of them.

Order: Clear first, so the cap exams of Success count the termination and the penalty both.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg import (
    apply_clear,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_robust_h12_env_cfg import (
    apply_robust,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_success_h12_env_cfg import (
    apply_success,
)


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_all_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg(
        play=play
    )
    return apply_robust(apply_success(apply_clear(cfg), play))
