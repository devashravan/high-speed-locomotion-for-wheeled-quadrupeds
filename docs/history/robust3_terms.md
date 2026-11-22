# Robust3 `model_1000`: the resolved training config (reference)

The submitted fallback (`submission/`, 7.66 m/s official) was trained with task
`xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust3-Dhav1w-Phase3`, built from a chain of 38 config files on `rith-run`.
This page lists what that chain resolves to; `robust3_env_resolved.yaml` has every parameter. Use it to copy proven settings into new tasks without the chain.

Wrapper functions (`speed_relaxed`, `speed_gated`, `adaptive_scaled`, `lane_scaled`) wrap an inner term named in their `params` (see the YAML).

## Rewards (name : function : weight)

| Term | Function | Weight |
|---|---|---|
| `track_lin_vel_x` | `speed_relaxed` | 2.0 |
| `track_lin_vel_x_lin` | `speed_relaxed` | 0.3 |
| `track_lin_vel_y_lin` | `track_lin_vel_y_lin` | 1.0 |
| `track_lin_vel_y` | `track_lin_vel_y_percmd_exp` | 1.0 |
| `track_avg_lin_vel_xy` | `speed_relaxed` | 0.5 |
| `track_ang_vel_z` | `speed_relaxed` | 1.0 |
| `lin_vel_z` | `speed_relaxed` | -2.0 |
| `ang_vel_xy` | `speed_relaxed` | -0.05 |
| `flat_orientation` | `speed_relaxed` | -2.5 |
| `base_height` | `speed_relaxed` | -5.0 |
| `joint_torques` | `speed_relaxed` | -2e-05 |
| `action_rate` | `speed_relaxed` | -0.08 |
| `smoothness` | `speed_relaxed` | -0.04 |
| `wheel_action_rate` | `action_rate_l2_term` | -0.01 |
| `wheel_action_smoothness` | `smoothness_term` | -0.005 |
| `wheel_air_dwell` | `wheel_air_dwell` | -1.0 |
| `wheel_contact_cycles` | `wheel_touchdown_rate` | -0.005 |
| `soft_landing` | `speed_relaxed` | -0.004 |
| `joint_deviation_hip` | `joint_deviation_l1` | -0.1 |
| `joint_pos_penalty` | `joint_pos_penalty` | -0.5 |
| `stand_still` | `stand_still` | -0.5 |
| `no_command_motion` | `no_command_base_velocity` | -0.005 |
| `directional_progress` | `directional_progress` | 1.0 |
| `off_direction` | `off_direction_penalty` | -0.5 |
| `ground_reaction_force_moving` | `speed_relaxed` | -2e-05 |
| `track_ang_vel_z_lin` | `speed_relaxed` | 1.0 |
| `wheel_slip` | `wheel_slip` | -0.05 |
| `joint_torque_rate` | `speed_relaxed` | -5e-08 |
| `joint_pos_limits` | `joint_pos_limits` | -1.0 |
| `energy_eff` | `speed_relaxed` | 0.5 |
| `leg_terrain_contact` | `undesired_load_bearing_contacts` | -1.0 |
| `self_collision` | `contact_count` | -3.0 |
| `riser_lift` | `riser_lift` | 1.0 |
| `riser_push` | `riser_push` | -1.0 |
| `pair_double_lift` | `pair_double_lift` | -1.0 |
| `terrain_rise` | `terrain_rise` | 3.0 |
| `heading_hold` | `lane_scaled` | -1.0 |
| `wheel_overspeed` | `wheel_overspeed` | -0.005 |
| `landing_descent` | `speed_gated` | -2.0 |
| `stance_stroke` | `stance_stroke_cleared` | 2.25 |
| `beyond_roll_speed` | `beyond_roll_speed` | 2.0 |
| `stance_leg_power` | `stance_leg_power` | 0.5 |
| `motor_operating_region` | `motor_operating_region` | -0.5 |
| `roll_lowpass` | `roll_lowpass` | -25.0 |
| `touchdown_rim_match` | `touchdown_rim_match` | -3.0 |
| `calf_speed_reserve` | `speed_gated` | -1.0 |
| `tilt_margin` | `tilt_margin` | -10.0 |
| `launch_accel` | `launch_accel` | 1.5 |
| `calf_end_stop` | `adaptive_scaled` | -30.0 |
| `hip_tuck` | `hip_tuck` | -20.0 |
| `swing_clearance` | `swing_clearance` | 3.0 |
| `energy_eff_run` | `speed_gated` | 0.5 |
| `sprint_speed` | `sprint_speed` | 3.0 |
| `wheel_brake` | `wheel_brake` | -0.02 |
| `overspeed` | `overspeed` | -1.0 |
| `lateral_slip` | `speed_gated` | -0.5 |
| `touchdown_cycle` | `touchdown_cycle_excess` | -0.3 |
| `leg_saturation` | `adaptive_scaled` | -0.3 |
| `leg_action_rate_run` | `adaptive_scaled` | -0.02 |
| `leg_smoothness_run` | `adaptive_scaled` | -0.01 |
| `wheel_clearance` | `wheel_clearance` | -60.0 |
| `touchdown_bounce` | `adaptive_scaled` | -0.2 |
| `leg_torque_balance` | `adaptive_scaled` | -2.0 |
| `stride_regularity` | `adaptive_scaled` | -0.1 |
| `stand_pose` | `adaptive_scaled` | -2.0 |
| `track_yaw_run` | `lane_scaled` | 2.0 |
| `turn_outward_lean` | `adaptive_scaled` | -1.0 |
| `calf_target_excess` | `adaptive_scaled` | -2.0 |
| `base_motion_run` | `adaptive_scaled` | -3.0 |
| `touchdown_vz` | `adaptive_scaled` | -0.02 |
| `diag_touchdown_sync_rate` | `adaptive_scaled` | 0.2 |
| `launch_transient` | `adaptive_scaled` | -2.0 |
| `fall_penalty` | `is_terminated` | -1000.0 |
| `thigh_speed_reserve` | `speed_gated` | -1.0 |
| `stance_brake_power` | `stance_brake_power` | -0.5 |
| `stance_leg_height` | `stance_leg_height` | 4.0 |
| `front_touchdown_ahead` | `touchdown_ahead_of_hip` | -5.0 |
| `front_stance_pitch_up` | `stance_pitch_up` | -0.5 |
| `stall` | `stall` | -2.0 |
| `line_drift` | `lane_scaled` | -1.0 |

## Terminations

| Term | Function | Weight |
|---|---|---|
| `time_out` | `time_out` |  |
| `base_contact` | `illegal_contact` |  |
| `bad_root_state` | `bad_root_state` |  |
| `fell_over` | `bad_orientation` |  |
| `self_contact` | `self_contact` |  |

## Events (randomisation, resets, pushes)

| Term | Function | Weight |
|---|---|---|
| `reset_base` | `reset_root_state_uniform` |  |
| `reset_robot_joints` | `reset_joints_by_offset` |  |
| `foot_friction` | `geom_friction` |  |
| `encoder_bias` | `encoder_bias` |  |
| `record_continue_state` | `record_continue_state` |  |
| `continue_from_recorded_state` | `continue_from_recorded_state` |  |
| `motor_strength` | `motor_characterisation_scale` |  |
| `wheel_contact_softness` | `scheduled_wheel_contact_softness` |  |
| `stride_regularity_reset` | `stride_regularity_reset` |  |
| `touchdown_vz_reset` | `touchdown_vz_reset` |  |
| `payload` | `payload_whole_body_com` |  |
| `lane_latency` | `lane_actuator_latency` |  |
| `lane_motor` | `lane_motor_characterisation` |  |
| `lane_ground` | `lane_ground_contact` |  |
| `lane_grass` | `lane_ground_contact` |  |
| `lane_payload` | `lane_payload` |  |
| `push_force` | `lane_push_impulse` |  |
| `yaw_moment` | `lane_yaw_moment` |  |

## Curricula

| Term | Function | Weight |
|---|---|---|
| `terrain_levels` | `terrain_levels_tracking` |  |
| `speed_levels` | `speed_from_tracking_stride3` |  |
| `phase_b` | `adaptive_penalty_weights` |  |
| `target_caps` | `terrain_target_speed_caps` |  |
| `speed_envelope` | `speed_envelope_ratio` |  |
| `robust_lanes` | `robust_lanes` |  |

## Commands

`twist`: `XTerraRobustVelocityCommandCfg`, `base_pose`: `UniformBasePoseCommandCfg`, `twist_target`: `LaneTargetVelocityCommandCfg`

## Terrain

24 m tiles, 20 rows x 10 columns; flat 0.62, random rough 0.14 (0.5-10 cm), obstacles 0.08 (2-10 cm, 150 boxes), curbs and inverted curbs 0.08 each (4-12 cm steps).

## Algorithm

`AnchoredCaTVelocityEstimatorPPO` (`submission/agent.yaml`): 12-frame mirror-equivariant velocity-estimator actor [512, 256, 128], std cap 0.4, CaT, teacher anchor.
