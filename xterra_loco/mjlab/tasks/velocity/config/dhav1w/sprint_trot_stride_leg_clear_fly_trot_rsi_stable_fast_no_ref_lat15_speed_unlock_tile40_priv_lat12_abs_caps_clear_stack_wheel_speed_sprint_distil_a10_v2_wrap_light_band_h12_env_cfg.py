"""...SprintDistilA10V2WrapLightBand: the wrapper-teacher stage with ``base_height_band`` at -2 instead of -10.

Why (distil_wrap2, 2026-11-28_22-49-59, iterations 11800 -> 12236, against v2's last 300 before model_11800):
the band was the largest reward term (-2.7 /s and growing, against +1.27 /s of forward tracking), and falls rose
only on the rough columns (fall_frac blocks 0.232 -> 0.299, bars 0.193 -> 0.270, random_rough 0.135 -> 0.170,
uneven 0.298 -> 0.318; flat 0.111 -> 0.109). The ray-spread fade (2 -> 5 cm under a 0.4 x 0.2 m patch) does not
see blocks and bars when the patch is on top of a block or between bars, so the body height the gait uses to
clear them was charged at full weight. At -2, 3 cm out of the band costs -0.72 /s, below forward tracking;
``base_height_moving`` (peak 0.445 m) still pulls towards the stance height everywhere.

Only that weight changes; networks, actor observations and ``deploy.yaml`` are the wrap stage's, so v2's
``model_11800`` resumes into it as before.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_wrap_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_wrap_h12_env_cfg,
)

BASE_HEIGHT_BAND_WEIGHT = -2.0  # wrap: -10.0


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_wrap_light_band_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_wrap_h12_env_cfg(play=play)
    assert cfg.rewards["base_height_band"].weight == -10.0, cfg.rewards["base_height_band"].weight
    cfg.rewards["base_height_band"].weight = BASE_HEIGHT_BAND_WEIGHT
    return cfg
