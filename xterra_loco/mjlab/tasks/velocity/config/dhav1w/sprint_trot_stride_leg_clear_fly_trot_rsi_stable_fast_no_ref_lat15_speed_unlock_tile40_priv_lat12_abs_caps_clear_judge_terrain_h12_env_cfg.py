"""...Tile40PrivLat12AbsCapsClearJudgeTerrain: Clear with ONE change of M.25: the judge's obstacles in training: potholes in ``uneven`` and the ``bars`` column (base change 1).

A single-change stage of M.25 (MOE_IMPLEMENTATION_REPORT.md, M.26): it resumes Clear ``model_6800`` like the
combined stages and is compared with ``clear_cont`` (Clear itself resumed the same way), so its sweep difference
is this change alone. The change is applied by the same ``apply_*`` function the combined stages use, so it is
exactly what that part of ``csw`` / ``csw_both`` trains with. Queue name ``only_terrain``.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_h12_env_cfg import apply_judge_terrain
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg,
)


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_judge_terrain_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_judge_terrain(dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg(play=play), play)
