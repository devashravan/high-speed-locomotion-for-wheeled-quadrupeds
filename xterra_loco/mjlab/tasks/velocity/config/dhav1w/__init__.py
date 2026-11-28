"""Register the xTerra DHAV-1W (wheeled) high-speed velocity task.

Registers ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: phase1's
obs/action/reward contract on the high-speed terrain (25 deg slope columns,
uneven ramping to 0.10 m, a 0.20-share 2 m drop). The speed curriculum ramps x
from 0.5 to 1.0 m/s -- a starting baseline, not a ceiling. Pure ROLLING tops out
at WHEEL_MAX_SPEED 40 rad/s x 0.086 m = 3.44 m/s, but that bounds the wheels
rather than the robot, which can also propel itself with its legs; see the
headroom note in ``phase1_highspeed_env_cfg.py``.

Training is stock PPO on a plain MLP actor-critic (``rl/runner.py``); the runner
subclass only asserts the interleaved deploy contract at startup (see
``rl_cfg.py``).
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
)
from .moe_rl_cfg import (
    Dhav1wMoeRunner,
    dhav1w_moe_baseline_ppo_runner_cfg,
    dhav1w_moe_estimator_baseline_ppo_runner_cfg,
    dhav1w_moe_ppo_runner_cfg,
)
from .velocity_estimator_new_env_cfg import dhav1w_velocity_estimator_new_env_cfg
from .xml_wheel_contact_env_cfg import dhav1w_velocity_estimator_xml_wheel_env_cfg
from .fall_penalty_env_cfg import dhav1w_velocity_estimator_fall_penalty_env_cfg
from .episode_continuation_env_cfg import dhav1w_episode_continuation_env_cfg
from .speed6_env_cfg import dhav1w_fall_penalty_speed6_env_cfg, dhav1w_speed6_env_cfg
from .moe_stable_lr_rl_cfg import dhav1w_moe_stable_lr_ppo_runner_cfg
from .moe_sprint_rl_cfg import dhav1w_moe_sprint_ppo_runner_cfg
from .moe_sprint_std_proj_rl_cfg import dhav1w_moe_sprint_std_proj_ppo_runner_cfg
from .moe_sprint_trot_rl_cfg import dhav1w_moe_sprint_trot_ppo_runner_cfg
from .moe_sprint_entropy_rl_cfg import dhav1w_moe_sprint_entropy_ppo_runner_cfg
from .moe_route_rl_cfg import dhav1w_moe_route_ppo_runner_cfg
from .moe_route_pin_rl_cfg import dhav1w_moe_route_pin_ppo_runner_cfg
from .moe_blend_rl_cfg import dhav1w_moe_blend_ppo_runner_cfg
from .moe_blend_sym_rl_cfg import dhav1w_moe_blend_sym_ppo_runner_cfg
from .moe_blend_sym_h12_rl_cfg import Dhav1wMoeHistoryRunner, dhav1w_moe_blend_sym_h12_ppo_runner_cfg
from .moe_stride_h12_rl_cfg import Dhav1wMoeStrideRunner, dhav1w_moe_stride_h12_ppo_runner_cfg
from .moe_sprint_leg_std_rl_cfg import dhav1w_moe_sprint_leg_std_ppo_runner_cfg
from .moe_gate_sharp_rl_cfg import dhav1w_moe_gate_sharp_ppo_runner_cfg
from .moe_sprint_wheel_std_rl_cfg import dhav1w_moe_sprint_wheel_std_ppo_runner_cfg
from .sprint_env_cfg import dhav1w_sprint_env_cfg
from .sprint5_env_cfg import dhav1w_sprint5_env_cfg
from .sprint5_capped_env_cfg import dhav1w_sprint5_capped_env_cfg
from .sprint_turn_env_cfg import dhav1w_sprint_turn_env_cfg
from .sprint_trot_env_cfg import dhav1w_sprint_trot_env_cfg
from .sprint_trot_barrier_env_cfg import dhav1w_sprint_trot_barrier_env_cfg
from .sprint_trot_exam_env_cfg import dhav1w_sprint_trot_exam_env_cfg
from .sprint_trot_steady_env_cfg import dhav1w_sprint_trot_steady_env_cfg
from .sprint_trot_stable_env_cfg import dhav1w_sprint_trot_stable_env_cfg
from .sprint_trot_stable_relax_env_cfg import dhav1w_sprint_trot_stable_relax_env_cfg
from .sprint_trot_lean_env_cfg import dhav1w_sprint_trot_lean_env_cfg
from .sprint_trot_sweep_env_cfg import dhav1w_sprint_trot_sweep_env_cfg
from .sprint_trot_sweep_wide_env_cfg import dhav1w_sprint_trot_sweep_wide_env_cfg
from .sprint_trot_spec_env_cfg import dhav1w_sprint_trot_spec_env_cfg
from .sprint_trot_spec_no_slope_env_cfg import dhav1w_sprint_trot_spec_no_slope_env_cfg
from .sprint_trot_spec_no_slope_h12_env_cfg import dhav1w_sprint_trot_spec_no_slope_h12_env_cfg
from .sprint_trot_stride_h12_env_cfg import dhav1w_sprint_trot_stride_h12_env_cfg
from .sprint_trot_stride_leg_clear_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_h12_env_cfg
from .sprint_trot_stride_leg_clear_floor_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_floor_h12_env_cfg
from .sprint_trot_stride_leg_clear_speed_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_speed_h12_env_cfg
from .sprint_trot_stride_leg_clear_robust_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_robust_h12_env_cfg
from .sprint_trot_stride_leg_clear_robust_calf_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_robust_calf_h12_env_cfg
from .sprint_trot_stride_leg_clear_gait_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_gait_h12_env_cfg
from .sprint_trot_stride_leg_clear_to_gait_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_to_gait_h12_env_cfg
from .sprint_trot_stride_leg_clear_hw_safe_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_hw_safe_h12_env_cfg
from .sprint_trot_stride_leg_clear_fly_trot_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_fly_trot_h12_env_cfg
from .moe_fly_trot_explore_rl_cfg import dhav1w_moe_fly_trot_explore_ppo_runner_cfg
from .moe_fly_trot_scratch_explore_rl_cfg import dhav1w_moe_fly_trot_scratch_explore_ppo_runner_cfg
from .moe_fly_trot_scratch_settle_rl_cfg import dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg
from .moe_fly_trot_wheel_mean_rl_cfg import dhav1w_moe_fly_trot_wheel_mean_ppo_runner_cfg
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_gap_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_gap_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_drive_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_drive_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_drive_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_drive_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_judge_terrain_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_judge_terrain_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_wheel_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_wheel_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_track_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_track_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_barrier_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_barrier_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stride_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stride_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_h12_env_cfg,
)
from .moe_distil_a10_rl_cfg import dhav1w_moe_distil_a10_ppo_runner_cfg
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_h12_env_cfg,
)
from .moe_distil_a10_v2_rl_cfg import dhav1w_moe_distil_a10_v2_ppo_runner_cfg
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_wrap_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_wrap_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_wrap_light_band_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_wrap_light_band_h12_env_cfg,
)
from .moe_distil_wrap_rl_cfg import dhav1w_moe_distil_wrap_ppo_runner_cfg
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_robust_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_robust_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_success_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_success_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_robust_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_robust_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_all_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_all_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_long_flight_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_long_flight_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_long_flight_pitch_hw_safe_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_long_flight_pitch_hw_safe_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_joint_ref_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_joint_ref_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_ref_light_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_ref_light_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_low_caps_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_low_caps_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_acs_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_acs_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_short_stance_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_short_stance_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_phase_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_phase_env_cfg,
)
from .moe_fly_trot_explore_h12_phase_rl_cfg import dhav1w_moe_fly_trot_explore_h12_phase_ppo_runner_cfg
from .sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h30_phase_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h30_phase_env_cfg,
)
from .moe_fly_trot_explore_h30_phase_rl_cfg import (
    Dhav1wMoePhaseRunner,
    dhav1w_moe_fly_trot_explore_h30_phase_ppo_runner_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h30_phase_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h30_phase_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg,
)
from .sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_near_ask_h12_phase_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_near_ask_h12_phase_env_cfg,
)
from .sprint_trot_ref_scratch_h30_phase_env_cfg import dhav1w_sprint_trot_ref_scratch_h30_phase_env_cfg
from .moe_ref_scratch_h30_phase_rl_cfg import dhav1w_moe_ref_scratch_h30_phase_ppo_runner_cfg
from .sprint_trot_ref_scratch_explore_h30_phase_env_cfg import dhav1w_sprint_trot_ref_scratch_explore_h30_phase_env_cfg
from .moe_ref_scratch_explore_h30_phase_rl_cfg import dhav1w_moe_ref_scratch_explore_h30_phase_ppo_runner_cfg
from .moe_ref_scratch_explore_capped_h30_phase_rl_cfg import (
    dhav1w_moe_ref_scratch_explore_capped_h30_phase_ppo_runner_cfg,
)
from .sprint_trot_ref_scratch_row_caps_h30_phase_env_cfg import dhav1w_sprint_trot_ref_scratch_row_caps_h30_phase_env_cfg
from .moe_ref_scratch_settle_h30_phase_rl_cfg import dhav1w_moe_ref_scratch_settle_h30_phase_ppo_runner_cfg
from .sprint_trot_stride_leg_clear_fly_trot_rsi_hip_ref_row_caps_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_hip_ref_row_caps_h12_env_cfg,
)
from .sprint_trot_ref_scratch_hip_ref_row_caps_h30_phase_env_cfg import (
    dhav1w_sprint_trot_ref_scratch_hip_ref_row_caps_h30_phase_env_cfg,
)
from .sprint_trot_straight_env_cfg import dhav1w_sprint_trot_straight_env_cfg
from .sprint_trot_wide_env_cfg import dhav1w_sprint_trot_wide_env_cfg
from .new_env_cfg import dhav1w_new_env_cfg
from .vpies_env_cfg import dhav1w_vpies_env_cfg
from .vpies_rl_cfg import Dhav1wVpiesRunner, dhav1w_vpies_ppo_runner_cfg
from .velocity_estimator_env_cfg import dhav1w_velocity_estimator_env_cfg
from .velocity_estimator_rl_cfg import (
    Dhav1wVelocityEstimatorRunner,
    dhav1w_velocity_estimator_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# VPIES without scaffold (vpies_env_cfg.py, vpies_rl_cfg.py): the same env,
# rewards and curriculum as Phase1, with 50-frame actor history, a dual
# short/long history encoder and a velocity estimator in front of the MLP head.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedVpies-Dhav1w-Phase1",
    env_cfg=dhav1w_vpies_env_cfg(),
    play_env_cfg=dhav1w_vpies_env_cfg(play=True),
    rl_cfg=dhav1w_vpies_ppo_runner_cfg(),
    runner_cls=Dhav1wVpiesRunner,
)

# Velocity estimator (velocity_estimator_env_cfg.py, velocity_estimator_rl_cfg.py):
# the same env, rewards and curriculum as Phase1, plus the estimator_target
# label group; a concurrent body-velocity estimator feeds the actor MLP.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedVelocityEstimator-Dhav1w-Phase1",
    env_cfg=dhav1w_velocity_estimator_env_cfg(),
    play_env_cfg=dhav1w_velocity_estimator_env_cfg(play=True),
    rl_cfg=dhav1w_velocity_estimator_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# Mixture-of-Experts study (moe_rl_cfg.py, MOE_PHASE0_AUDIT.md section 8): one
# env, dhav1w_new_env_cfg unchanged, for every row; only the actor (and the MoE
# load-balancing loss) differs. M0/M0L are the single-MLP baseline and capacity
# control, M1-M4 the MoE variants.
_MOE_STUDY = {
    "M0": (dhav1w_moe_baseline_ppo_runner_cfg, {"hidden_dims": (512, 256, 128)}, Dhav1wVelocityRunner),
    "M0L": (dhav1w_moe_baseline_ppo_runner_cfg, {"hidden_dims": (768, 384, 192)}, Dhav1wVelocityRunner),
    "M1": (dhav1w_moe_ppo_runner_cfg, {"routing": "dense", "aux_coef": 0.0}, Dhav1wMoeRunner),
    "M2": (dhav1w_moe_ppo_runner_cfg, {"routing": "sparse", "aux_coef": 0.0}, Dhav1wMoeRunner),
    "M3": (dhav1w_moe_ppo_runner_cfg, {"routing": "sparse", "aux_coef": 0.01}, Dhav1wMoeRunner),
    "M3b": (dhav1w_moe_ppo_runner_cfg, {"routing": "sparse_st", "aux_coef": 0.01}, Dhav1wMoeRunner),
    "M4": (dhav1w_moe_ppo_runner_cfg, {"routing": "sparse_st", "aux_coef": 0.01, "num_experts": 3}, Dhav1wMoeRunner),
}
for _tag, (_rl_fn, _rl_kwargs, _runner) in _MOE_STUDY.items():
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeedMoe{_tag}-Dhav1w-Phase1",
        env_cfg=dhav1w_new_env_cfg(),
        play_env_cfg=dhav1w_new_env_cfg(play=True),
        rl_cfg=_rl_fn(**_rl_kwargs),
        runner_cls=_runner,
    )

# The same study with the concurrent velocity estimator (as in the
# VelocityEstimator task): env = new_env_cfg + the estimator's label group only.
_MOE_EST_STUDY = {
    "M0Est": (dhav1w_moe_estimator_baseline_ppo_runner_cfg, {}, Dhav1wVelocityEstimatorRunner),
    "M3Est": (dhav1w_moe_ppo_runner_cfg, {"routing": "sparse", "aux_coef": 0.01, "estimator": True}, Dhav1wMoeRunner),
    "M3bEst": (dhav1w_moe_ppo_runner_cfg, {"routing": "sparse_st", "aux_coef": 0.01, "estimator": True}, Dhav1wMoeRunner),
}
for _tag, (_rl_fn, _rl_kwargs, _runner) in _MOE_EST_STUDY.items():
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeedMoe{_tag}-Dhav1w-Phase1",
        env_cfg=dhav1w_velocity_estimator_new_env_cfg(),
        play_env_cfg=dhav1w_velocity_estimator_new_env_cfg(play=True),
        rl_cfg=_rl_fn(**_rl_kwargs),
        runner_cls=_runner,
    )

# The estimator rows on the wheel contact of dhav1w.xml (condim 6, friction
# 0.8/0.02/0.01, default solimp), which xTerra's evaluator simulates; the rows
# above use FULL_COLLISION's condim-3 wheel. Env-only change: warm-start from
# the matching row above.
for _tag in ("M0Est", "M3bEst"):
    _rl_fn, _rl_kwargs, _runner = _MOE_EST_STUDY[_tag]
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeedMoe{_tag}Xml-Dhav1w-Phase1",
        env_cfg=dhav1w_velocity_estimator_xml_wheel_env_cfg(),
        play_env_cfg=dhav1w_velocity_estimator_xml_wheel_env_cfg(play=True),
        rl_cfg=_rl_fn(**_rl_kwargs),
        runner_cls=_runner,
    )

# M3bEst, second round: LR schedule on the KL of states that kept their expert,
# entropy 0.005, and a fall penalty. Same network and experiment name as
# M3bEst, so an M3bEst checkpoint resumes onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2-Dhav1w-Phase1",
    env_cfg=dhav1w_velocity_estimator_fall_penalty_env_cfg(),
    play_env_cfg=dhav1w_velocity_estimator_fall_penalty_env_cfg(play=True),
    rl_cfg=dhav1w_moe_stable_lr_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# M3bEstV2 + HOUND's episode state continuation (25% of eligible endings carry
# their state into the next episode, |dcmd| <= 2 m/s) and 1 s start ramp.
# Env-only change: an M3bEst / M3bEstV2 checkpoint resumes onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2Cont-Dhav1w-Phase1",
    env_cfg=dhav1w_episode_continuation_env_cfg(),
    play_env_cfg=dhav1w_episode_continuation_env_cfg(play=True),
    rl_cfg=dhav1w_moe_stable_lr_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# M3bEstV2 and M3bEstV2Cont with the speed curriculum raised to 6 m/s
# (cap-scaled error bars, lateral-acceleration yaw limit, tracking weights
# rising with the cap). Env-only change: an M3bEst / V2 / V2Cont checkpoint
# resumes onto either.
for _tag, _env_fn in (("M3bEstV2S6", dhav1w_fall_penalty_speed6_env_cfg),
                      ("M3bEstV2ContS6", dhav1w_speed6_env_cfg)):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeedMoe{_tag}-Dhav1w-Phase1",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=dhav1w_moe_stable_lr_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
        runner_cls=Dhav1wMoeRunner,
    )

# M3bEstV2ContS6 plus soumil_old's Stage 5/5b sprint recipe (sprint lane,
# speed rewards, speed-gated stride penalties), the XML wheel contact and an
# action std cap of 0.5 (sprint_env_cfg.py, moe_sprint_rl_cfg.py). Same
# network and experiment name: a M3bEstV2ContS6 checkpoint resumes onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_env_cfg(),
    play_env_cfg=dhav1w_sprint_env_cfg(play=True),
    rl_cfg=dhav1w_moe_sprint_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# The sprint task with the sprint lane narrowed to U(3.5, 5.0) m/s
# (sprint5_env_cfg.py): more practice in the 3.5-4.2 m/s gap where the policy
# still rolls. Env-only change: a sprint-run checkpoint resumes onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6Sprint5Xml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint5_env_cfg(),
    play_env_cfg=dhav1w_sprint5_env_cfg(play=True),
    rl_cfg=dhav1w_moe_sprint_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# Sprint5Xml with sprint_speed capped at the command (sprint5_capped_env_cfg.py):
# overshoot past the command no longer pays. Env-only change: a sprint /
# sprint5 checkpoint resumes onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6Sprint5CapXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint5_capped_env_cfg(),
    play_env_cfg=dhav1w_sprint5_capped_env_cfg(play=True),
    rl_cfg=dhav1w_moe_sprint_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# Sprint5CapXml + half the sprint lane turning, a strict (std 0.3 m/s) forward
# tracking reward and a sprint range of U(3.5, min(cap + 1, 6))
# (sprint_turn_env_cfg.py). Env-only change: a sprint5cap checkpoint resumes
# onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTurnXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_turn_env_cfg(),
    play_env_cfg=dhav1w_sprint_turn_env_cfg(play=True),
    rl_cfg=dhav1w_moe_sprint_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# SprintTurnXml with the action std projected into its 0.5 cap after every
# update (moe_sprint_std_proj_rl_cfg.py): the wheel std parameters sat above
# the cap, where the clamp passes no gradient, so the wheel noise was frozen.
# Same network: a SprintTurnXml checkpoint resumes onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTurnStdXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_turn_env_cfg(),
    play_env_cfg=dhav1w_sprint_turn_env_cfg(play=True),
    rl_cfg=dhav1w_moe_sprint_std_proj_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# SprintTurnXml with a diagonal trot instead of a bound (trot_gait,
# flight_penalty), roll/pitch stability kept at speed, heading_hold -2, sprints
# over obstacles, pushes to 300 N (sprint_trot_env_cfg.py), and the action std
# pulled back into its cap with entropy 0.001 (moe_sprint_trot_rl_cfg.py).
# Same network: a SprintTurnXml checkpoint resumes onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_env_cfg(play=True),
    rl_cfg=dhav1w_moe_sprint_trot_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# SprintTrotXml with a wide symmetric stance (stance_width, stance_symmetry), a
# per-step trot reward (diagonal_swing) with bound / gallop / pace lifts and
# flight charged, stance wheels paid for keeping driving torque
# (stance_wheel_headroom, stance_retraction x2), ang_vel_xy x4, and the wheel
# action std capped at 0.25. Same network: a SprintTrotXml checkpoint resumes onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotWideXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_wide_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_wide_env_cfg(play=True),
    rl_cfg=dhav1w_moe_sprint_wheel_std_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# SprintTrotWide + a relaxed-log-barrier cost on the forward speed error,
# stance_wheel_headroom gated on achieved speed, stance_symmetry faded out at
# trot speed, flight_penalty back to -1, a 0.2 m/s floor under the best speed
# cap, and entropy_coef 0.002. Same network: a SprintTrotWideXml checkpoint
# resumes onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotBarrierXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_barrier_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_barrier_env_cfg(play=True),
    rl_cfg=dhav1w_moe_sprint_entropy_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# SprintTrotBarrier + the speed exam judged on the policy mean (10 % of envs,
# flat column, act with the mean and are the only ones examined), the speed
# barrier from 0.5-1.5 m/s commanded, stance_wheel_headroom x2, yaw-rate and
# lateral barriers, off_direction x2, the leg std capped at 0.30 and
# entropy_coef 0.001. Same network: a SprintTrotBarrierXml
# checkpoint resumes onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotExamXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_exam_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_exam_env_cfg(play=True),
    rl_cfg=dhav1w_moe_sprint_leg_std_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# SprintTrotExam with the speed exam on settled, unpushed tracking and an
# acceleration floor; 4-20 cm obstacles instead of stairs; 0.1-0.2 s pushes with
# push recovery; speed-scaled yaw barrier; gap closing; low-speed leg power;
# a per-state gate entropy loss so the experts specialise. Same network as
# SprintTrotExam: its checkpoints resume onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSteadyXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_steady_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_steady_env_cfg(play=True),
    rl_cfg=dhav1w_moe_gate_sharp_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# SprintTrotExam with the settled speed exam (as SprintTrotSteady), the rear
# calves charged near their end stop, a symmetric, wider stance, the yaw-rate
# barrier scaled up on rough terrain and with speed, and the forward lag in
# the 2 s after a command change charged (sprint_trot_stable_env_cfg.py).
# SprintTrotExam rl cfg (wheel std 0.25, leg std 0.30, no gate entropy loss).
# Same network: SprintTrotExam checkpoints (model_21999) resume onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStableXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stable_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stable_env_cfg(play=True),
    rl_cfg=dhav1w_moe_sprint_leg_std_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# SprintTrotStable with the speed exam's raise bar at max(0.35, 0.10 cap)
# instead of 0.08 cap (sprint_trot_stable_relax_env_cfg.py). Same network and
# rl cfg: SprintTrotStable checkpoints resume onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStableRelaxXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stable_relax_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stable_relax_env_cfg(play=True),
    rl_cfg=dhav1w_moe_sprint_leg_std_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# SprintTrotStableRelax with the persistent (1 s mean) yaw-rate and lateral
# tracking offsets charged (sprint_trot_straight_env_cfg.py). Same network and
# rl cfg: SprintTrotStableRelax checkpoints (model_25699) resume onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStraightXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_straight_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_straight_env_cfg(play=True),
    rl_cfg=dhav1w_moe_sprint_leg_std_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# SprintTrotStraight minus seven reward terms (four that never fire, one
# duplicate, two left/right terms; sprint_trot_lean_env_cfg.py), trained with
# MoeRoutePPO (moe_route_rl_cfg.py): expert 0 copied into expert 1 on the
# first load, the gate supervised by measured speed (boundary 3.8 m/s), and
# the left/right mirror loss on the mean action. Same network: SprintTrotStraight
# checkpoints (model_27198) resume onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotLeanXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_lean_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_lean_env_cfg(play=True),
    rl_cfg=dhav1w_moe_route_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# Routing comparison on SprintTrotLean with the leg-sweep reward paid up to
# 3.0 m/s (sprint_trot_sweep_env_cfg.py) and the routing loss held at 0.5
# (moe_route_pin_rl_cfg.py). The two tasks differ only in the actor's routing:
# top-1 (SprintTrotSweep) or the gate-weighted sum of both experts
# (SprintTrotSweepBlend, moe_blend_rl_cfg.py). Same network: SprintTrotLean
# checkpoints (model_30197) resume onto both.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSweepXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_sweep_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_sweep_env_cfg(play=True),
    rl_cfg=dhav1w_moe_route_pin_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSweepBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_sweep_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_sweep_env_cfg(play=True),
    rl_cfg=dhav1w_moe_blend_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# The same routing comparison with the stance-width penalty doubled
# (sprint_trot_sweep_wide_env_cfg.py): top-1 (SprintTrotSweepWide) and dense
# (SprintTrotSweepWideBlend). Same network: SprintTrotLean checkpoints
# (model_30197) resume onto both.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSweepWideXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_sweep_wide_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_sweep_wide_env_cfg(play=True),
    rl_cfg=dhav1w_moe_route_pin_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSweepWideBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_sweep_wide_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_sweep_wide_env_cfg(play=True),
    rl_cfg=dhav1w_moe_blend_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# SprintTrotSweepWideBlend on the problem statement's envelope
# (sprint_trot_spec_env_cfg.py: PS terrains without stairs, vx 6.5 / vy 0.6 /
# wz 1.1, whole-body payload, lateral pushes, changing friction, per-terrain
# speed caps) with the mirror loss at 0.3 (moe_blend_sym_rl_cfg.py). Same
# network: SprintTrotSweepWideBlend checkpoints (model_33196) resume onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSpecBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_spec_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_spec_env_cfg(play=True),
    rl_cfg=dhav1w_moe_blend_sym_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# SprintTrotSpecBlend without the slope columns, with the per-terrain speed
# caps moved only when a 200-episode window's Wilson bounds clear the fall bars
# (sprint_trot_spec_no_slope_env_cfg.py). Same network: SprintTrotSweepWideBlend
# checkpoints (model_33196) resume onto it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSpecNoSlopeBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_spec_no_slope_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_spec_no_slope_env_cfg(play=True),
    rl_cfg=dhav1w_moe_blend_sym_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeRunner,
)

# SprintTrotSpecNoSlopeBlend with a 12-frame actor history
# (sprint_trot_spec_no_slope_h12_env_cfg.py, moe_blend_sym_h12_rl_cfg.py). The
# input grows 360 -> 720; Dhav1wMoeHistoryRunner widens a 6-frame
# SprintTrotSpecNoSlopeBlend checkpoint at load with the policy unchanged, so
# it resumes onto this task.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotSpecNoSlopeH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_spec_no_slope_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_spec_no_slope_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_blend_sym_h12_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeHistoryRunner,
)

# SprintTrotStride (sprint_trot_stride_h12_env_cfg.py, moe_stride_h12_rl_cfg.py):
# SprintTrotSpecNoSlopeH12 + stroke / stride-frequency / body-height rewards,
# thigh-calf torque soft limit at 90 %, heading_hold unscaled again, 7 redundant
# rewards removed, terrain flat 30 / blocks 15 / obstacles 15 / drop 10 / random
# rough 15 / uneven 15 (steps 10 -> 15 cm), payload 10-25 kg, friction and push
# strength growing with the terrain row. Resumes model_33196 through the
# 6 -> 12 frame widening.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_stride_h12_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClear (sprint_trot_stride_leg_clear_h12_env_cfg.py):
# SprintTrotStride + quadratic left-right axle clearance penalty (rear legs
# collided at speed on model_34800). Resumes model_34800.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_stride_h12_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFloor (sprint_trot_stride_leg_clear_floor_h12_env_cfg.py):
# LegClear with the speed cap free to fall 0.4 m/s below its best (was 0.2).
# Resumes LegClear model_35900.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFloorH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_floor_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_floor_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_stride_h12_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearSpeed (sprint_trot_stride_leg_clear_speed_h12_env_cfg.py):
# LegClearFloor with the speed exam on row-0 friction and pushes, per-terrain
# caps cut at 20 % error (raised under 12 %), stroke-length reward removed,
# stride rate paid to 0.15 s, rolling-gated stance sweep to 3.5 m/s, 97 %
# torque limit on the flat sprint, payload 10-15 kg. Resumes LegClear model_35900.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearSpeedH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_speed_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_speed_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_stride_h12_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearRobust (sprint_trot_stride_leg_clear_robust_h12_env_cfg.py):
# LegClearFloor with LegClearSpeed's terrain-cap bars, nominal speed exam,
# 10-15 kg payload and flat-sprint torque relax, but its stride rewards;
# flat-column forward commands held under cap - 0.3 x payload / 15 kg - 0.1 x
# row difficulty, flat sprint envs pushed as row 0, no speed-cap floor, and
# turning at speed paid toward a 3 m/s^2 sideways limit (turning sprints draw
# |wz| from 40-100 % of the yaw cap). Resumes LegClear model_35900.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearRobustH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_robust_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_robust_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_stride_h12_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearRobustCalf (sprint_trot_stride_leg_clear_robust_calf_h12_env_cfg.py):
# LegClearRobust + calf speed above 85 % of no-load charged from a 4.2 -> 5.0
# m/s command, and lin_vel_z relaxed to 0.2 of its weight from 5.0 -> 5.5 m/s,
# so the stride can speed up on the thighs. Trained beside LegClearRobust from
# LegClear model_35900.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearRobustCalfH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_robust_calf_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_robust_calf_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_stride_h12_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearGait (sprint_trot_stride_leg_clear_gait_h12_env_cfg.py):
# LegClearRobust without the flat-sprint push exemption and the condition
# headroom, the command's sideways-acceleration limit at track_yaw_at_speed's
# 3 m/s^2, and a flat sprint gait from 4.5 -> 5.5 m/s: flight allowed, straighter
# stance knee, shallower swing fold, shorter stride. Resumes Robust model_36500.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearGaitH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_gait_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_gait_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_stride_h12_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearToGait (sprint_trot_stride_leg_clear_to_gait_h12_env_cfg.py):
# LegClearGait with its flat-sprint gait levers replaced by the trajectory
# optimisation's flying trot (analysis/feasibility/): stride periods and
# flights paid toward the optimum for the commanded speed and payload, shorter
# strides no longer paid on flat sprints, flight counted as a trot phase, and
# per-pair stance calf targets; swing fold limit removed. Resumes LegClear
# model_35900.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearToGaitH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_to_gait_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_to_gait_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_stride_h12_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearHwSafe (sprint_trot_stride_leg_clear_hw_safe_h12_env_cfg.py):
# LegClear with the calf end stop priced to bind (calf_limit_overrun -10 -> -80)
# and calf / wheel speeds past no-load charged (the sim2sim evaluator FAILs
# model_35900 on both). Resumes LegClear model_35900.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearHwSafeH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_hw_safe_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_hw_safe_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_stride_h12_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrot (sprint_trot_stride_leg_clear_fly_trot_h12_env_cfg.py,
# moe_fly_trot_explore_rl_cfg.py): ToGait with flight no longer charged at
# sprint speed (wheel_air_dwell, wheel_contact_cycles, lin_vel_z), its flying-trot
# terms on every sprint terrain and paid twice as much, and leg std cap
# 0.30 -> 0.40 with entropy 0.002. Resumes LegClear model_35900.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotLongFlight
# (sprint_trot_stride_leg_clear_fly_trot_long_flight_h12_env_cfg.py): FlyTrot with
# sprint_flight_time_to paying only flights longer than 30 ms (linear up to the TO
# flight time, 0 past 2x it), so one-step hops no longer pay. Same network and RL
# cfg as FlyTrot.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotLongFlightH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_long_flight_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_long_flight_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotLongFlightPitchHwSafe
# (sprint_trot_stride_leg_clear_fly_trot_long_flight_pitch_hw_safe_h12_env_cfg.py):
# LongFlight + sprint_pitch (trunk pitch toward the TO gait's, 3 deg band, from
# 3.2 -> 4.2 m/s) + HwSafe's calf end stop and no-load speed terms. Same network
# and RL cfg as FlyTrot.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotLongFlightPitchHwSafeH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_long_flight_pitch_hw_safe_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_long_flight_pitch_hw_safe_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotJointRef
# (sprint_trot_stride_leg_clear_fly_trot_joint_ref_h12_env_cfg.py): LongFlightPitchHwSafe
# + sprint_joint_ref, a dense reward for each leg's thigh and calf following the
# trajectory optimisation's flying trot (to_joint_reference.py), timed from the
# leg's own touchdown, at sprint commands. Same network and RL cfg as FlyTrot.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotJointRefH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_joint_ref_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_joint_ref_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsi
# (sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg.py): JointRef + DeepMimic's
# reference-state initialisation: half the eligible flat resets start mid-stride on the
# speed-capped flying trot (to_rsi_reference.py) at 5-7.5 m/s; the pose reward follows
# the same trajectory; speed paid to 7.5 m/s. Same network and RL cfg as JointRef.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFast
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_h12_env_cfg.py): Rsi plus the
# model_39300 analysis fixes: roll_attitude (roll on every terrain), accel_pitch (pitch
# while catching up with the command), a wider stance_width floor, payload COM shifts on
# the box corners, one actuator latency per episode on every actuator with a 20 -> 35 ms
# curriculum, tracking weights raised faster with the speed cap and the sprint torque
# relaxation on every terrain. Same network and RL cfg as Rsi: model_39300 resumes.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastRefLight
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_ref_light_h12_env_cfg.py):
# RsiStableFast with sprint_joint_ref 4 -> 2 and sprint_stride_period_to 0.5 -> 0.25.
# The TO reference cannot be held in the sim even with its own torques as
# feedforward (-1.45 m/s per cycle at 6 m/s), so its pull is halved. Same network
# and RL cfg as Rsi: model_39300 resumes.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastRefLightH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_ref_light_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_ref_light_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRef
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_h12_env_cfg.py):
# RsiStableFast without the TO imitation (sprint_joint_ref and sprint_stride_period_to
# removed, RSI starts off), for a resume of model_36899 (HwSafe), the last checkpoint
# trained without TO terms. Same network and RL cfg as Rsi.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_h12_env_cfg.py):
# NoRef with the actuator latency held at 5 / 10 / 15 ms per episode (no 20 -> 35 ms
# curriculum). Same network and RL cfg as Rsi.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15H12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlock
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg.py):
# Lat15 on xTerra's measured leg-motor curve with scatter, the speed cap following
# the held speed, accel_pitch / flight / stance-width relaxed at unreachable
# commands, and a touchdown rim-match term. Same network and RL cfg as Rsi.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg(
        play=True
    ),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockScratch: the SpeedUnlock
# env trained from scratch with moe_fly_trot_scratch_explore_rl_cfg.py (std caps off,
# entropy 0.01, normalised critic, high expert tied until fast). Same actor network.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockScratchH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_h12_env_cfg(
        play=True
    ),
    rl_cfg=dhav1w_moe_fly_trot_scratch_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40Scratch
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_h12_env_cfg.py):
# SpeedUnlockScratch with falls graded on the tile where they happen (terrain levels,
# per-terrain caps, flat speed exam), 40 m tiles at the same terrain density and 20 s
# episodes. Same network and RL cfg as SpeedUnlockScratch: its checkpoints resume.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40ScratchH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_h12_env_cfg(
        play=True
    ),
    rl_cfg=dhav1w_moe_fly_trot_scratch_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivScratch
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_h12_env_cfg.py):
# SpeedUnlockTile40Scratch with the randomised payload, wheel friction and push /
# yaw-moment wrench in the critic (414 -> 432 inputs). Train from scratch: the
# critic input changed, so no checkpoint loads. Actor and deploy contract unchanged.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivScratchH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_h12_env_cfg(
        play=True
    ),
    rl_cfg=dhav1w_moe_fly_trot_scratch_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat1Scratch
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_h12_env_cfg.py):
# SpeedUnlockTile40PrivScratch with lateral commands up to +-1 m/s, the ceiling growing
# 0.5 -> 1.0 m/s with each env's terrain row. Same network: Tile40Priv checkpoints resume.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat1ScratchH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_h12_env_cfg(
        play=True
    ),
    rl_cfg=dhav1w_moe_fly_trot_scratch_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat1LowCapsScratch
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_low_caps_h12_env_cfg.py):
# Tile40PrivLat1Scratch with every per-terrain speed cap starting at 2.0 m/s (floor 1.0) so the
# cap exams run from the start; resuming a Tile40PrivLat1 checkpoint clamps its saved caps to 2.0.
# Same network: Tile40PrivLat1 checkpoints resume.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat1LowCapsScratchH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_low_caps_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat1_low_caps_h12_env_cfg(
        play=True
    ),
    rl_cfg=dhav1w_moe_fly_trot_scratch_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsSettleScratch
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_h12_env_cfg.py,
# moe_fly_trot_scratch_settle_rl_cfg.py): LowCaps with lateral commands up to +-1.2 m/s (0.5 -> 1.2 with the
# terrain row), terrain caps that also promote on a small absolute error, and the action noise brought down
# (wheel std 0.5, leg 0.40, entropy 0.002). Same network: LowCaps checkpoints resume.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsSettleScratchH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_h12_env_cfg(
        play=True
    ),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsWheelMean
# (moe_fly_trot_wheel_mean_rl_cfg.py; the env is the AbsCapsSettleScratch task's, unchanged): resumes a Settle
# checkpoint (model_4400) with a squared-hinge penalty on the raw wheel actor mean beyond +-9 (the 45 rad/s wheel
# target clip over the 5 rad/s action scale). Model_4400 / 5400 output 13-15, so the wheel target sits on the clip
# on 96-99 % of the steps. Same network, deploy contract and std schedule: Settle checkpoints resume strictly.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsWheelMeanH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_h12_env_cfg(
        play=True
    ),
    rl_cfg=dhav1w_moe_fly_trot_wheel_mean_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# Stages 2-5 of the report's plan (MOE_IMPLEMENTATION_REPORT.md, M.22), each resuming model_4400 of the AbsCapsSettle run
# for 2500 iterations: one change on top of AbsCapsCeil (Settle with the per-terrain cap ceilings +0.5), and the last one all of them. Same network and deploy contract.

# ...AbsCapsCeil: every per-terrain command-cap ceiling +0.5 m/s (rough / obstacles / uneven 6.0, blocks / drop 5.5); the base of
# the Clear, Success, Robust and All stages. Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsCeilH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_ceil_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClear: a self-collision TERMINATION (any touch of the self_contact sensor above 1 N ends the episode, the judge fails any self-contact); the AbsCapsSettle env otherwise, Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearGap (MOE_IMPLEMENTATION_REPORT.md, M.24): Clear with leg_pair_clearance_xz replaced by a barrier on the geometric gap
# between the same-side wheel cylinders (FL-RL, FR-RR); resumes model_6800 of the Clear run. Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearGapH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_gap_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_gap_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearStackWheel (MOE_IMPLEMENTATION_REPORT.md, M.25): the M.25 base and control: Clear + bars and potholes, the stacked-disturbance curriculum, wheel drive headroom (target 39, speed band 37-40 rad/s, no idle stance spin) and one-sided forward tracking. Resumes model_6800 of the Clear run; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearStackWheelH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearStackWheelGap (MOE_IMPLEMENTATION_REPORT.md, M.25): M.25 clearance stage: the base + wheel-pair and wheel-calf clearance barriers, x2 off the flat column. Resumes model_6800 of the Clear run; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearStackWheelGapH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearStackWheelSpeed (MOE_IMPLEMENTATION_REPORT.md, M.25): M.25 speed stage: the base + thigh-driven stride (front reach at touchdown, swing braking-work cost, touchdown rim match, stance wheel headroom) with the clearance barriers as a guard, sprint smoothness relax, axis-gated standstill. Resumes model_6800 of the Clear run; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearStackWheelSpeedH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearStackWheelSpeedSprint (MOE_IMPLEMENTATION_REPORT.md, M.31): the Speed stage + A10's sprint pay (min(vx, cmd) - 5 on commands >= 5 m/s), five effort penalties halved from 4.5 to 5.5 m/s commanded, and a front thigh stop 25 deg back of default. Resumes csw_speed model_8800; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearStackWheelSpeedSprintH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearStackWheelGapSpeed (MOE_IMPLEMENTATION_REPORT.md, M.25): M.25 both: the base + Gap + Speed. Resumes model_6800 of the Clear run; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearStackWheelGapSpeedH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearStackWheelGapSpeedRobust (MOE_IMPLEMENTATION_REPORT.md, M.25): M.25 queued: GapSpeed + Robust's payload-free share 0.10 and push cooldown 3-6 s. Resumes model_6800 of the Clear run; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearStackWheelGapSpeedRobustH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_robust_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_robust_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearJudgeTerrain (MOE_IMPLEMENTATION_REPORT.md, M.26): single-change stage, Clear + the judge's obstacles in training: potholes in ``uneven`` and the ``bars`` column (base change 1). Resumes model_6800 of the Clear run; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearJudgeTerrainH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_judge_terrain_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_judge_terrain_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearStack (MOE_IMPLEMENTATION_REPORT.md, M.26): single-change stage, Clear + the stacked-disturbance curriculum (base change 2) on Clear's own obstacle columns (uneven, blocks, obstacles: no bars here). Resumes model_6800 of the Clear run; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearStackH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearWheel (MOE_IMPLEMENTATION_REPORT.md, M.26): single-change stage, Clear + the wheel drive headroom costs (base change 3: target 39, speed band 37-40 rad/s, idle stance spin, torque at speed), ramped in. Resumes model_6800 of the Clear run; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearWheelH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_wheel_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_wheel_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearTrack (MOE_IMPLEMENTATION_REPORT.md, M.26): single-change stage, Clear + the one-sided forward tracking (base change 4: no progress pay past the command, overshoot and high-speed shortfall costs). Resumes model_6800 of the Clear run; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearTrackH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_track_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_track_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearBarrier (MOE_IMPLEMENTATION_REPORT.md, M.26): single-change stage, Clear + the Gap stage's clearance barriers (wheel pair and wheel to rear lower calf, x2 off the flat column). Resumes model_6800 of the Clear run; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearBarrierH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_barrier_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_barrier_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearStride (MOE_IMPLEMENTATION_REPORT.md, M.26): single-change stage, Clear + the Speed stage's stride terms alone (front reach, swing braking work, touchdown rim match, stance wheel headroom, sprint smoothness relax), without its clearance guard and axis-gated standstill. Resumes model_6800 of the Clear run; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearStrideH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stride_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stride_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearDrive (MOE_IMPLEMENTATION_REPORT.md, M.27): M.27 single-change stage: Clear + the drive posture terms (thigh sweep, stance knee extension, stance wheel push). Resumes model_6800 of the Clear run; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearDriveH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_drive_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_drive_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsClearStackWheelGapSpeedDrive (MOE_IMPLEMENTATION_REPORT.md, M.27): M.27: every M.25 change (csw_both) + the drive posture terms. Resumes model_6800 of the Clear run; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearStackWheelGapSpeedDriveH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_drive_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_gap_speed_drive_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsSuccess: collision-aware terrain and fleet cap exams (a self-contacting episode counts as a fall) and the fleet cap raise ceiling 6.5 m/s; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsSuccessH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_success_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_success_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsRobust: stacked disturbances twice as frequent (payload share 0.90, push cooldown 3-6 s) and the per-axis standstill penalty; Settle RL config.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsRobustH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_robust_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_robust_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...AbsCapsAll: Clear + Success + Robust together with the WheelMean RL config (stage 1).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsAllH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_all_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_all_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_wheel_mean_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockAcs
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_acs_h12_env_cfg.py):
# SpeedUnlock with adaptive command scheduling (Tao et al. 2026) on half of the sprint
# lane: forward command = current speed + U[-1, 1] m/s, resampled every 2 s. Same
# network and RL cfg as Rsi; trained side by side with SpeedUnlock.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockAcsH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_acs_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_acs_h12_env_cfg(
        play=True
    ),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockCapRestore
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_h12_env_cfg.py):
# SpeedUnlock with model_36899's (HwSafe) speed-cap bars: raise below max(0.35, 0.10 x cap)
# m/s of at-cap error, lower above max(0.5, 0.14 x cap), at most 0.2 m/s below the best cap.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockCapRestoreH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_h12_env_cfg(
        play=True
    ),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockCapRestoreAcs
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_h12_env_cfg.py):
# SpeedUnlockCapRestore plus SpeedUnlockAcs's adaptive command scheduling on half of the
# sprint lane (current speed + U[-1, 1] m/s, resampled every 2 s).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockCapRestoreAcsH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_h12_env_cfg(
        play=True
    ),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockCapRestoreAcsShortStance
# (sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_short_stance_h12_env_cfg.py):
# CapRestoreAcs with self-collision as a termination, a same-side front-rear axle clearance
# penalty, the stroke pay capped at 0.24 m and shorter stances (0.13 -> 0.09 s) paid at sprint.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockCapRestoreAcsShortStanceH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_short_stance_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_cap_restore_acs_short_stance_h12_env_cfg(
        play=True
    ),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiImit
# (sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_env_cfg.py): Rsi with DeepMimic's
# imitation share: sprint_joint_ref 4 -> 12, plus sprint_trunk_ref (trunk height and
# pitch along the reference stride, flat). Same network and RL cfg as Rsi.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiImitH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiImitH12Phase
# (sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_phase_env_cfg.py,
# moe_fly_trot_explore_h12_phase_rl_cfg.py): RsiImit with a gait-phase estimator in the
# actor (per-leg contact and time since touchdown, regressed against the phase_target
# group, fed to gate and experts with v_hat), at the 12-frame history: the phase probe on
# model_39300 found 30 frames no better. Actor input and deploy.yaml unchanged; the actor
# network gains the estimator and 8 head columns. Rsi / RsiImit checkpoints resume with
# the policy unchanged.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiImitH12PhaseBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_phase_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_phase_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_h12_phase_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiImitH30Phase
# (sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h30_phase_env_cfg.py,
# moe_fly_trot_explore_h30_phase_rl_cfg.py): RsiImit with a 30-frame actor history (one
# reference stride) and a gait-phase estimator in the actor (per-leg contact and time since
# touchdown, regressed against the phase_target group, fed to gate and experts with v_hat).
# Architecture change (input 720 -> 1800 + 8 head columns); deploy.yaml history_size 30.
# 12-frame RsiImit / Rsi checkpoints resume, widened at load with the policy unchanged.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiImitH30PhaseBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h30_phase_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h30_phase_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_h30_phase_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoePhaseRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiWide
# (sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg.py): RsiImit with the wide
# speed-capped reference (4.0-7.5 m/s, 0 / 10 / 15 kg; imitation and flight relaxation from
# 4.0 m/s), reference starts on 65% of eligible resets on flat and the rough columns, perturbed,
# 30% lagging behind their command, rolling starts at 1.0-3.4 m/s on flat, all within the speed
# caps; the references fade with the terrain row on the rough columns. Same network and RL cfg
# as RsiImit, so its checkpoints resume.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiWideH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiWideH30Phase
# (sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h30_phase_env_cfg.py): RsiWide with the
# 30-frame history and gait-phase estimator of RsiImitH30Phase (phase scale 1.0 s for the
# wide reference's 0.94 s strides). Architecture change; 12-frame RsiWide / RsiImit / Rsi
# checkpoints resume widened at load.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiWideH30PhaseBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h30_phase_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h30_phase_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_h30_phase_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoePhaseRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiWideRowCapsH12Phase
# (sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg.py,
# moe_fly_trot_explore_h12_phase_rl_cfg.py): RsiWide with the gait-phase estimator of
# RsiImitH12Phase (12-frame history, phase scale 1.0 s) and one speed cap per band of
# terrain rows on each capped column instead of one per column. Actor input and deploy.yaml
# unchanged; RsiImit / RsiWide checkpoints resume with the phase head added at zero weight.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiWideRowCapsH12PhaseBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_h12_phase_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiWideRowCapsNearAskH12Phase
# (sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_near_ask_h12_phase_env_cfg.py,
# moe_fly_trot_explore_h12_phase_rl_cfg.py): RowCapsH12Phase with over-asked commands on a
# quarter of the cut resamples (was half), shown at most 1 m/s above the terrain cap (was up
# to the fleet cap). Same network and deploy.yaml; RowCaps checkpoints resume as they are.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiWideRowCapsNearAskH12PhaseBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_near_ask_h12_phase_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_near_ask_h12_phase_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_h12_phase_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotRefScratchH30Phase
# (sprint_trot_ref_scratch_h30_phase_env_cfg.py, moe_ref_scratch_h30_phase_rl_cfg.py):
# RsiWideH30Phase trained from scratch, with a privileged critic (payload, wheel friction,
# push wrench, gait phase; inputs normalised) and the MoE's high expert tied to the low one
# until the fast regime appears. Same actor and deploy contract as RsiWideH30Phase.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstSprintTrotRefScratchH30PhaseBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_ref_scratch_h30_phase_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_ref_scratch_h30_phase_env_cfg(play=True),
    rl_cfg=dhav1w_moe_ref_scratch_h30_phase_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoePhaseRunner,
)

# SprintTrotRefScratchExploreH30Phase
# (sprint_trot_ref_scratch_explore_h30_phase_env_cfg.py, moe_ref_scratch_explore_h30_phase_rl_cfg.py):
# RefScratchH30Phase, whose run stood still for 470 iterations, with Phase1's exploration
# (entropy 0.01, no wheel / leg std caps, std up to 4.0), Phase1's linear forward-tracking
# term and Hwangbo et al.'s cost curriculum (costs 0.3x -> 1x over ~2000 updates, fall penalty
# in full). Same actor, critic and deploy contract as RefScratchH30Phase.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstSprintTrotRefScratchExploreH30PhaseBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_ref_scratch_explore_h30_phase_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_ref_scratch_explore_h30_phase_env_cfg(play=True),
    rl_cfg=dhav1w_moe_ref_scratch_explore_h30_phase_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoePhaseRunner,
)

# SprintTrotRefScratchExploreCappedH30Phase (moe_ref_scratch_explore_capped_h30_phase_rl_cfg.py):
# RefScratchExplore with the action std capped again (wheels 1.0, legs 0.5) and entropy 0.005,
# after that run's uncapped std grew to 4.0 and tripped it from a 3.5 m/s cap on. Same env;
# resumes RefScratchExplore checkpoints (algorithm settings only).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstSprintTrotRefScratchExploreCappedH30PhaseBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_ref_scratch_explore_h30_phase_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_ref_scratch_explore_h30_phase_env_cfg(play=True),
    rl_cfg=dhav1w_moe_ref_scratch_explore_capped_h30_phase_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoePhaseRunner,
)

# SprintTrotRefScratchRowCapsSettleH30Phase
# (sprint_trot_ref_scratch_row_caps_h30_phase_env_cfg.py, moe_ref_scratch_settle_h30_phase_rl_cfg.py):
# RefScratchExploreCapped with one speed cap per band of terrain rows (as RowCaps; the blocks
# column sat at its 2.0 m/s floor on its hard rows' falls) and the action noise brought down
# toward the MoE line's (wheel std cap 1.0 -> 0.5, leg 0.5 -> 0.40, entropy 0.005 -> 0.002).
# Same actor, critic and deploy contract; resumes RefScratchExploreCapped checkpoints.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstSprintTrotRefScratchRowCapsSettleH30PhaseBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_ref_scratch_row_caps_h30_phase_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_ref_scratch_row_caps_h30_phase_env_cfg(play=True),
    rl_cfg=dhav1w_moe_ref_scratch_settle_h30_phase_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoePhaseRunner,
)

# SprintTrotStrideLegClearFlyTrotRsiHipRefRowCaps
# (sprint_trot_stride_leg_clear_fly_trot_rsi_hip_ref_row_caps_h12_env_cfg.py): RsiWide with the
# reference re-solved at mu 0.6 with the hip-abduction torque (0.144 Fz - z Fy) <= 36 N.m, the inward
# force sharing the friction cone (to_rsi_reference_hip.py), and one speed cap per band of terrain rows. No phase
# estimator, no over-ask. Same network, runner and experiment as RsiImit: resumes model_43200.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiHipRefRowCapsH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_hip_ref_row_caps_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_hip_ref_row_caps_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_fly_trot_explore_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoeStrideRunner,
)

# SprintTrotRefScratchHipRefRowCapsSettleH30Phase
# (sprint_trot_ref_scratch_hip_ref_row_caps_h30_phase_env_cfg.py, moe_ref_scratch_settle_h30_phase_rl_cfg.py):
# RefScratchRowCapsSettle with the reference re-solved within the hip-abduction motor and mu 0.6. Same actor, critic, rl cfg and
# deploy contract; resumes RefScratchRowCapsSettle checkpoints.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstSprintTrotRefScratchHipRefRowCapsSettleH30PhaseBlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_ref_scratch_hip_ref_row_caps_h30_phase_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_ref_scratch_hip_ref_row_caps_h30_phase_env_cfg(play=True),
    rl_cfg=dhav1w_moe_ref_scratch_settle_h30_phase_ppo_runner_cfg(**_MOE_EST_STUDY["M3bEst"][1]),
    runner_cls=Dhav1wMoePhaseRunner,
)

# ...AbsCapsClearStackWheelSpeedSprintDistilA10 (DISTIL_PROGRESS.md §4, Arpit_Distil): the csw_sprint env plus the
# teacher_a10 (A10's 50-frame input) and distill_route groups; KickstartPPO adds behaviour cloning to A10 on flat
# sprint commands and to the starting policy elsewhere. Same networks and experiment name as csw_sprint: resume
# 2026-11-27_03-21-33_csw_sprint model_10800. The ...RetainOnly variant drops the A10 term (ablation).
for _suffix, _teacher in (("DistilA10", "default"), ("DistilRetainOnly", None)):
    _rl_kwargs = dict(_MOE_EST_STUDY["M3bEst"][1])
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearStackWheelSpeedSprint{_suffix}H12BlendXml-Dhav1w-Phase1",
        env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_h12_env_cfg(),
        play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_h12_env_cfg(play=True),
        rl_cfg=(
            dhav1w_moe_distil_a10_ppo_runner_cfg(**_rl_kwargs)
            if _teacher == "default"
            else dhav1w_moe_distil_a10_ppo_runner_cfg(teacher_path=None, **_rl_kwargs)
        ),
        runner_cls=Dhav1wMoeStrideRunner,
    )

# ...SprintDistilA10V2 (DISTIL_PROGRESS.md §7): the P4 corrections (route on the tile under the robot, over-asked
# commands on the capped columns, column-cap floors at model_10800's, 85 % torque margin on all motors and on the
# teachers' labels, posture terms, lag 1-4; batch-normalised BC, lambda_B held at 1, narrower A10 region). Resume
# 2026-11-27_03-21-33_csw_sprint model_10800 as P4. ...DistilRetainOnlyV2 is its control (A10 term off).
for _suffix, _teacher in (("DistilA10V2", "default"), ("DistilRetainOnlyV2", None)):
    _rl_kwargs = dict(_MOE_EST_STUDY["M3bEst"][1])
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearStackWheelSpeedSprint{_suffix}H12BlendXml-Dhav1w-Phase1",
        env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_h12_env_cfg(),
        play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_h12_env_cfg(play=True),
        rl_cfg=(
            dhav1w_moe_distil_a10_v2_ppo_runner_cfg(**_rl_kwargs)
            if _teacher == "default"
            else dhav1w_moe_distil_a10_v2_ppo_runner_cfg(teacher_path=None, **_rl_kwargs)
        ),
        runner_cls=Dhav1wMoeStrideRunner,
    )

# ...SprintDistilA10V2Wrap (DISTIL_PROGRESS.md §8): the wrapper-teacher stage. Teacher = v2 11800 with fixed
# observation-only corrections (scripts/distil/make_wrapped_teacher.py) on every non-stack sample, plus the
# motor-efficiency rewards. Resume the v2 run (2026-11-28_06-24-54_distil_a10_v2) model_11800.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearStackWheelSpeedSprintDistilA10V2WrapH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_wrap_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_wrap_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_distil_wrap_ppo_runner_cfg(**dict(_MOE_EST_STUDY["M3bEst"][1])),
    runner_cls=Dhav1wMoeStrideRunner,
)

# ...SprintDistilA10V2WrapLightBand: the wrap stage with base_height_band -10 -> -2 (distil_wrap2 lost stability on
# blocks / bars / rough while the band was its largest term). Resume v2's model_11800 as for the wrap stage.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCapsClearStackWheelSpeedSprintDistilA10V2WrapLightBandH12BlendXml-Dhav1w-Phase1",
    env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_wrap_light_band_h12_env_cfg(),
    play_env_cfg=dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_wrap_light_band_h12_env_cfg(play=True),
    rl_cfg=dhav1w_moe_distil_wrap_ppo_runner_cfg(**dict(_MOE_EST_STUDY["M3bEst"][1])),
    runner_cls=Dhav1wMoeStrideRunner,
)
