# TG teacher: reward table, curriculum, PPO settings, probe gate, distillation recipe

Date 2026-11-07. Branch `soumil_old`. Scope: turn `reports/Fast legged gait RL literature.md` and its five notes into a concrete recipe for a simulation-only trajectory-generator (TG) teacher in the style of arXiv 2601.10723 (gait library -> per-leg clock -> nominal axle positions -> IK -> joint targets, policy outputs residuals), with RUNNING gaits (flight phases, 3-4 Hz, swing fraction > 0.5, stance retraction while the wheel rolls at hub speed), trained from scratch with PPO in mjlab, then distilled by DAgger into the unchanged stateless 360 -> 16 student. Nothing here modifies a tracked file. Everything marked **[inferred]** is my own reasoning; everything else quotes code (path:line) or the literature notes (link).

Companion throwaway script and its output: `research_notes/TG teacher design/estimate_magnitudes.py` / `.out` (pure math, no simulator).

---

## 0. Sources read and conventions

Literature: `reports/Fast legged gait RL literature.md` (full) and `research_notes/Fast legged gait RL literature/{fast_legged_running_rl, gait_conditioned_clock_policies, pmtg_wheeled_paper_lineage, distillation_and_warm_start, wheeled_legged_hybrid_rl}.md` (full).

Code: `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py` (2749 lines, every `def`), `mdp/go2_parity_rewards.py` (1486 lines, names + the foot terms), `config/dhav1w/{env_cfgs, phase1_env_cfg, phase1_highspeed_env_cfg, phase2_env_cfg, phase3_env_cfg, rl_cfg}.py`, `mdp/{curriculums, commands}.py`, `assets/dhav1w/{dhav1w_constants.py, xmls/dhav1w.xml}`, `CHANGES.md` (all stages), `.venv/Lib/site-packages/mjlab/managers/reward_manager.py`, `.venv/Lib/site-packages/rsl_rl/algorithms/{ppo,distillation}.py`, `.venv/Lib/site-packages/mjlab/actuator/dc_actuator.py`, `scripts/top_speed.py`, `runs/p3_s5b/README.md`, `runs/p3_s5c/{teacher_run1_summary.txt, probe_last.log}`, and the reverted attempt via `git show stage5c-attempt1:<path>` (its `CHANGES.md` section, design spec, `rewards.py` additions, `commands.py` `GaitClockCommand`, `rl/distill.py`, `rl/teacher.py`, `scripts/probe_teacher.py`, the `phase3_env_cfg.py` and `rl_cfg.py` diffs).

### 0.1 Reward manager semantics (mjlab `reward_manager.py`)

- `compute(dt)` (lines 116-133): for each term with `weight != 0`, `value = func(env, **params) * weight * dt` (`scale_by_dt=True` default), `nan_to_num` -> 0, summed into `reward_buf`; `_step_reward[:, i] = value / dt` = the **per-step rate** `raw * weight` (what the probe prints).
- A term with `weight == 0.0` is **not evaluated at all** (lines 122-124), so it is also not logged; to log a diagnostic you need a non-zero weight or a metrics term.
- `reset()` (lines 100-114): `Episode_Reward/<term>` = mean over the resetting envs of `sum_t(raw * weight * dt)` divided by `max_episode_length_s`. At stage 5 `episode_length_s = 30` (`phase2_env_cfg.py:79,232`), so **TensorBoard shows (mean per-step `raw*weight`) x (episode length / 30 s)**: a term paying +2.0/step on the 19 % of envs in the sprint lane over full episodes reads ~0.38; an env that falls at 12 s contributes 0.4x its rate. All magnitudes in section 3 are **per-step rates** (`raw*weight`), not TensorBoard numbers.
- The total is a plain weighted **sum**; there is no multiplicative container (section 3.5).

### 0.2 Robot numbers used below

- Leg actuators (`dhav1w_constants.py:24-91`): hip/thigh `effort_limit = saturation_effort = 40` N m, `velocity_limit = 19.0315` rad/s; knee 80 N m, 9.516 rad/s; PD 40 / 1.0; wheels `effort 14` N m, `velocity_limit 45` (no-load), practical `WHEEL_MAX_SPEED 40`, `DHAV1W_WHEEL_RADIUS 0.086` (line 191) -> pure rolling 3.44 m/s. Action scales (lines 181-189): hip 0.125, thigh/calf 0.25 rad per unit, wheel 5.0 rad/s per unit, wheel target clipped at +-45 (`env_cfgs.py:190`).
- mjlab's `dc_motor_clip` (`dc_actuator.py:25-47`) is a linear torque-speed line `sat * (1 - w/w_nl)` with the braking side `sat * (-1 - w/w_nl)`: HOUND's motor-operating-region clip ([arXiv 2312.17507](https://arxiv.org/html/2312.17507)) is therefore **already in the simulator**; above 45 rad/s a grounded wheel is forced to brake (the stage-5 docstring, `phase3_env_cfg.py:66-69`).
- Geometry (MJCF `dhav1w.xml`): hip joints at (+-0.2235, +-0.0535, 0) from the base (lines 106, 135, 164, 193); thigh link 0.25 m (line 117); calf -> axle (0, 0.046, -0.2209) (line 124); abduction lever arm 0.09815 + 0.04597 = 0.1441 m; half track 0.1976 (matches `rl_cfg.py:264`). Joint ranges: abduction +-0.8378, thigh [-1.7169, 2.5758], knee [-2.80, -0.86] rad (lines 35-43), soft factor 0.9 (`dhav1w_constants.py:159`). Default pose thigh 0.65 / 0.87, calf -1.44 / -1.37528 (front / rear) puts both axles 0.354 m below the hip (rear axle 8.4 cm ahead of its hip), hip 0.440 m above ground (= `_STANCE_HEIGHT_M 0.44049`, `phase1_highspeed_env_cfg.py:51`). Fore-aft reach at that height: +-0.31 m at full extension, +-0.22 m at the soft knee limit (script section A).
- Froude v^2/(g * 0.354): 3.44 -> 3.4, 4.6 -> 6.1, 5.0 -> 7.2, 5.5 -> 8.7. Every published robot above Fr 2 used a flight-phase gait ([report](../../reports/Fast%20legged%20gait%20RL%20literature.md), section "Hardware above 4 m/s").

### 0.3 The one kinematic fact that fixes the TG design

Script section B: at 5 m/s and 3.5 Hz with a 0.6 swing fraction, stance lasts 114 ms (5.7 policy steps). A wheel **held** in stance would need the axle to sweep 0.57 m (the body's travel during stance), far beyond the +-0.22 m reach; a wheel rolling at the 40 rad/s cap (3.44 m/s) needs only `(5.0 - 3.44) * 0.114 = 0.18 m` of leg retraction. So the stage-5 picture of "wheel held, leg pushing" (`phase3_env_cfg.py:70-72`) is kinematically impossible at running cadence; the running stance must be **wheel rolling at hub speed (<= 40 rad/s) plus 1.1-2.1 m/s of axle retraction**, exactly the mechanism the report derives ([report](../../reports/Fast%20legged%20gait%20RL%20literature.md), "physics of beating the rim speed"). Also: the ballistic apex of a 2-beat flight phase at 3-4 Hz is millimetres (vz 0.1-0.3 m/s), so `lin_vel_z` is nearly inert for these gaits and the body's vertical motion is pitch, not height.

---

## 1. Inventory of what exists

### 1.1 `mdp/rewards.py`: every function (line: `name(signature)` -- what it computes)

- 23 `energy_consumption(env, asset_cfg)` -- sum |tau * qdot| over the joint ids (`qfrc_actuator`).
- 42 `joint_displacement_l1(env, asset_cfg)` -- sum |q - q_default|.
- 51 `stand_still_penalty(env, command_name="twist", command_threshold=0.1, asset_cfg)` -- joint deviation gated to ||cmd|| < thr.
- 69 `no_command_base_velocity(env, command_name, command_threshold, asset_cfg, wheel_asset_cfg, max_lin_vel, max_ang_vel, max_wheel_vel)` -- ||v_xy||^2 + w_z^2 (+ sum w_wheel^2), clamped, at zero command.
- 125 `feet_air_time_variance(env, sensor_name, max_air_time=0.4)` -- variance over feet of clamped `current_air_time`.
- 156 `orientation_command(env, command_name, asset_cfg)` -- ||g_xy - g_target(pitch_cmd, roll_cmd)||^2.
- 195 `_band_std_k_lin`, 217 `_axis_band_k`, 233 `_percmd_err2`, 378 `_percmd_axis_err2` -- helpers: per-command std `clip(k*|cmd|, std_min, std_max)`, band coefficient published by the speed curriculum.
- 286 `track_lin_vel_xy_percmd_exp(env, command_name, k=0.4, std_min=0.25, std_max=1.5, anisotropic=False, std_min_y=None, asset_cfg)` -- exp(-||e_xy||^2/std^2).
- 315 `track_avg_lin_vel_xy_percmd_exp(..., window_s=1.0, ...)` -- same on a 1 s EMA of v_xy (state on `env._xt_avgvel_*`).
- 352 `track_ang_vel_z_percmd_exp(env, command_name, k, std_min, std_max=2.0, asset_cfg)` -- exp(-e_yaw^2/std^2).
- 403 `track_lin_vel_x_percmd_exp(env, command_name, k, std_min, std_max=1.5, asset_cfg)` / 431 `track_lin_vel_y_percmd_exp(..., std_max=1.0)` -- single-axis exp kernels.
- 468 `mechanical_power_pos(env, asset_cfg)` -- sum max(0, tau*qdot).
- 478 `mechanical_cot(env, command_name, mass_kg=22.9, min_speed=0.5, asset_cfg)` -- P+ / (m g max(|v_cmd|, 0.5)).
- 501 `cot_efficiency(env, command_name, mass_kg, min_speed, cot_scale=0.4, k, std_min, std_max=1.6, asset_cfg)` -- bounded AER-style bonus K_track * exp(-CoT/0.4), CoT from sum |tau*qdot| (the evaluator's power).
- 539 `wheel_stumble(env, sensor_name, ratio=4.0, force_threshold=10.0)` -- count of wheels with ||F_xy|| > ratio |F_z|.
- 562 `contact_count(env, sensor_name)` -- number of sensor primaries in contact.
- 591 `riser_state(env, sensor_name, asset_cfg, force_threshold=15, hold_s=0.5, landed_rise=0.03, ratio=1.5, trigger_steps=3, command_name, stall_frac=0.7, command_threshold)` -- cached per-wheel riser flags (stair stage); 683 `riser_any(env)`; 691 `stance_symmetry(env, command_name, max_cmd=0.3)`; 711 `riser_lift(...)`; 732 `riser_push(...)`; 749 `pair_double_lift(...)`; 765 `terrain_rise(env, height_sensor_name, h_ref=0.10, max_rise=0.05, asset_cfg)`; 792 `heading_hold(env, command_name, max_err=0.5, max_yaw_cmd=0.35, asset_cfg)`.
- 824 `wheel_slip(env, sensor_name, site_cfg, wheel_cfg, wheel_radius=0.086, contact_force=1.0, max_slip=5.0, lateral_only=False)` -- sum over wheels in contact of `sqrt((v_fwd - omega*R)^2 + v_lat^2)` with the AXLE site velocity in the base frame, clamped per wheel; `lateral_only` -> |v_lat|. **This is the contact-point slip** (hub velocity minus omega x R) the literature asks for; stage 5 runs it lateral-only (`phase3_env_cfg.py:170-182`).
- 875 `lateral_trot_sync(env, sensor_name, command_name, std=0.1, max_err=0.2, vy_threshold=0.15)` -- clock-free diagonal sync x anti-sync kernel under lateral commands.
- 913 `_reserve_bounds`; 935 `torque_reserve(env, u0=0.90, asset_cfg)` -- bounded shoulder on |tau| / tau_max(omega) (the DC-motor line); 969 `joint_velocity_reserve(env, u0=0.85, asset_cfg, max_excess)` -- shoulder on |omega| / omega_nl.
- 1019 `_stand_scale`; 1041 `base_height_command(env, command_name, height_sensor_name, asset_cfg, twist_command_name, stand_scale, stand_threshold, max_error, over_height_gain)` -- (clearance - target)^2 clamped, upright-gated.
- 1107 `track_lin_vel_x_exp(env, std, command_name, asset_cfg)`; 1126 `track_lin_vel_x_lin(env, scale, command_name, asset_cfg)` -- clamp(1 - |e|/scale, 0, 1); 1153 `track_lin_vel_y_exp`; 1169 `track_lin_vel_y_lin`; 1192 `track_ang_vel_z_lin`.
- 1211 `joint_mirror(env, asset_cfg, mirror_joints, relative_to_default=False)`.
- 1256 `orientation_command_terrain_relative(env, command_name, sensor_names, max_slope_deg=40, pitch_up_scale=1.0, asset_cfg, twist_command_name, stand_scale, stand_threshold)` -- attitude error against the local terrain normal (= `orientation_command` with `sensor_names=()`).
- 1344 `orientation_command_slope_gated`; 1378 `pitch_up_when_stalled_at_step`; 1451 `pitch_up_on_limb_contact` -- stair helpers.
- 1546 `class feet_nominal_position` (exp kernel on xy distance of the axle sites from their FK nominal); 1662 `class feet_distance_from_hips`.
- 1685 `_action_term_cols`; 1725 `action_rate_l2_term(env, action_term_names, max_delta)` -- sum (a_t - a_{t-1})^2 over the named action terms; 1749 `smoothness_term(env, action_term_names, max_delta, local_index)` -- sum (a_t - 2a_{t-1} + a_{t-2})^2; 1776 `action_saturation_l2_term(env, action_term_names, threshold, max_excess)` -- deadzone penalty on |a|.
- 1819 `joint_pos_penalty(env, command_name, asset_cfg, stand_still_scale, velocity_threshold, command_threshold, riser_relax=0, speed_relax=0, speed_v0=3.2, speed_v1=4.2)` -- ||q - q_default|| with stand scaling, riser and speed relaxations.
- 1867 `wheel_air_dwell(env, sensor_name, grace=0.01, ramp=0.04, command_name, relax_max, vy_ref, wz_ref, stall_relax, stall_velocity_threshold, command_threshold, stall_relax_hold, riser_relax, riser_ramp, speed_relax, speed_v0, speed_v1)` -- mean over wheels of clamp((air - grace)/ramp, 0, 1).
- 1964 `wheel_touchdown_rate(env, sensor_name, command_name, lateral_relax_max, vy_ref, riser_relax, speed_relax, speed_v0, speed_v1)` -- touchdown events per second (registered as `wheel_contact_cycles`).
- 2001 `_wheel_contact_force_mag`; 2017 `ground_reaction_force_when_moving(env, sensor_name, command_name, command_threshold, reference_force, max_excess)` -- sum max(0, |F_i| - ref)^2 while moving; 2068 `ground_reaction_force_when_stalled(...)` -- load imbalance while parked.
- 2111 `foot_trapped_under_step(...)`; 2176 `stance_contact_when_still(env, sensor_name, command_name, command_threshold=0.05, grace=0.15, ramp=0.15)` -- feet held up while told to stand.
- 2217 `track_lin_vel_axis_exp(env, command_name, axis, k, k_cross=0.11, std_base=0.09, std_max, asset_cfg)`; 2261 `track_avg_lin_vel_axis_exp(...)`.
- 2317 `support_polygon_margin(points_xy, active, query_xy, eps)`; 2405 `_whole_body_com_state`; 2433 `com_outside_support_polygon(env, sensor_name, asset_cfg, alpha=0.10, contact_force_threshold, safety_margin, min_contacts=3, max_distance)`.
- 2540 `terminated_after_iters(env, start_iter, steps_per_iter)` -- termination indicator switched on after a PPO iteration (`common_step_counter // steps_per_iter`): the pattern for any iteration-gated weight ramp.
- 2572 `speed_gate(env, command_name, v0=3.2, v1=4.2)` -- g = clip((|vx_cmd| - v0)/(v1 - v0), 0, 1), keyed on the COMMAND.
- 2593 `speed_relaxed(env, _inner, _cmd="twist", _v0, _v1, _relax=0.5, **inner_params)` -- `inner(...) * (1 - _relax * g)` wrapper by dotted name (`_speed_relax` helper in `phase3_env_cfg.py:135-146`).
- 2619 `bound_gait(env, sensor_name, command_name, v0, v1, std=0.1, max_err=0.2, overlap_tol=0.05)` -- clock-free pair sync x (1 - four-down overlap) x g.
- 2659 `wheel_overspeed(env, asset_cfg, limit=44.0)` -- sum max(0, |omega| - 44).
- 2678 `stance_retraction(env, sensor_name, site_cfg, command_name, v0, v1, max_rate=2.0, contact_force=10.0)` -- g x mean over contact wheels of clamp(v_base_x - v_axle_x, 0, 2).
- 2717 `wheel_air_time(env, sensor_name, command_name, v0, v1, max_air=0.25)` -- g x mean clamped current air time.
- 2735 `sprint_speed(env, command_name, cmd_min=3.5, v_floor=3.0, v_ceiling=6.0, asset_cfg)` -- (cmd >= 3.5) x clamp(v_x - 3, 0, 3).

### 1.2 `mdp/go2_parity_rewards.py` (names and signatures; foot terms in detail)

`track_lin_vel_xy_exp(env, std, command_name, asset_cfg)` 41; `track_avg_lin_vel_xy_exp(..., window_s)` 56; `track_ang_vel_z_exp` 96; `lin_vel_z_l2(env, asset_cfg, max_vel)` 112; `ang_vel_xy_l2(env, asset_cfg, max_rate)` 131; `flat_orientation_l2` 149; `joint_torques_l2(env, asset_cfg)` 157; `action_rate_l2(env, max_delta)` 163; `feet_air_time(env, sensor_name, command_name, threshold, command_threshold=0.1)` 182 -- **sum_feet (last_air_time - threshold) * first_contact, zero below the command threshold: the legged_gym/Rapid-Locomotion term, net negative for any swing shorter than `threshold`** (Rapid Locomotion used 0.5 s, [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824)); `undesired_contacts` 204; `undesired_load_bearing_contacts(env, sensor_name, threshold, horizontal_ratio, any_direction_threshold)` 222; `joint_mirror` 264; `is_terminated(env)` 302; `joint_acc_l2_clamped(env, max_joint_acc=80, asset_cfg)` 316; `joint_torque_rate_l2(env, asset_cfg)` 350; `joint_acc_l2` 398; `energy` 403; `smoothness(env, max_delta)` 411; `pitch_orientation_l2` 426; `air_time_variance_penalty(env, sensor_name, command_name, command_threshold, clip_time=0.5)` 431 -- variance of last air/contact times within the diagonal pairs (0,3) and (1,2); `raibert_foothold_reward(env, sensor_name, asset_cfg, ref_body_names, command_name, f0=1.2, k_f=0.5, f_min, f_max=3.0, duty_low=0.5, duty_min=0.3, ...)` 457 -- exp kernel on the touchdown error to the Raibert target 0.5*t_stance*v_ref (+ centrifugal), gated; `joint_deviation_l1` 515; `base_height(env, target_height, sensor_name, asset_cfg)` 521; `slope_aligned_orientation` 553; `flat_orientation_slope_gated` 586; `joint_pos_limits(env, asset_cfg)` 610; `joint_vel_limits(env, soft_ratio, max_violation, vel_limit, asset_cfg)` 623; `stand_still(env, command_name, command_threshold, velocity_threshold, upright_gravity_z, asset_cfg)` 641; `joint_pos_penalty(env, command_name, asset_cfg, stand_still_scale, velocity_threshold, command_threshold)` 669; `ipsilateral_foot_distance` 695; `feet_slide(env, sensor_name, asset_cfg)` 715 -- sum of the SITE horizontal speed in contact (= vehicle speed for a wheel: wrong for this robot, `CHANGES.md` section Stage 1); `soft_landing(env, sensor_name, command_name, command_threshold, max_force, lateral_relax_max, vy_ref)` 733 -- peak contact force at first contact; `soft_landing_impulse_rate` 765; `foot_descent_penalty(env, asset_cfg, contact_sensor_name, command_name, d_max=1.5, command_threshold)` 784 -- downward axle speed sampled once at touchdown, in [0,1] per foot; `foot_clearance_reward(env, sensor_name, height_sensor_name, asset_cfg, target_height, command_name, command_threshold, over_clearance_weight, max_clearance_error=0.25, huber_knee)` 852 -- (target - clearance)^2 (or Huber) on swing feet, clearance read from a per-foot `TerrainHeightSensor` `.data.heights [B, F]` (NOT phase-indexed, swing = `current_contact_time <= 0`); `directional_progress(env, command_name, command_threshold, max_progress_rate, asset_cfg, cmd_cap_factor)` 930 -- high-water-mark new ground along the commanded world direction, rate clamped at min(max_progress_rate, cmd_cap_factor*|cmd|); `off_direction_penalty` 1206; `body_lift_when_stalled` 1247; `stall_gate` 1271; `feet_clearance_when_stalled` 1309; `lift_limb_on_face_contact` 1340; `flipped_over_penalty` 1377; `_gait_freq_duty(v_ref, f0, k_f, f_min, f_max, duty_low, duty_min, v_duty_start, v_duty_end)` 1386 -- the only f(v), duty(v) law in the repo (linear, clamped); `gait_cadence_reward(env, sensor_name, command_name, ..., f0=1.2, k_f=0.5, f_max=3.0, duty_low=0.5, duty_min=0.3, ...)` 1411 -- exp kernels on last air / contact durations against the law's t_swing, t_stance, paid at touchdown / lift-off; `class GaitReward` 1443 -- trot diagonal sync x anti-sync (`sync*asyncr`).

### 1.3 The stage-5 reward set model_9799 trained on (43 terms, per-step `raw*weight`)

Assembled from `phase1_env_cfg.py:154-346` -> `phase1_highspeed_env_cfg.py` -> `phase2_env_cfg.py` -> `phase3_env_cfg.py` stages 1-5 (`XT_STAGE=5`). `g = speed_gate(3.2, 4.2)`.

| term | function | weight | params / stage-5 gate |
|---|---|---|---|
| track_lin_vel_x | xr.track_lin_vel_x_percmd_exp | 1.0 | k 0.4, std [0.1, 2.4] (2.4 = 0.4 * 6, `phase3:400-402`) |
| track_lin_vel_x_lin | xr.track_lin_vel_x_lin | 0.3 | scale 5.0 |
| track_lin_vel_y | xr.track_lin_vel_y_percmd_exp | 1.0 | std fixed 0.5 (`phase2:131-134`) |
| track_lin_vel_y_lin | xr.track_lin_vel_y_lin | 1.0 | scale 1.0 |
| track_avg_lin_vel_xy | xr.track_avg_lin_vel_xy_percmd_exp | 0.5 | std [0.1, 1.62], window 1 s |
| track_ang_vel_z | xr.track_ang_vel_z_percmd_exp | 1.0 | std [0.1, 0.5] (`phase3:190-192`) |
| track_ang_vel_z_lin | xr.track_ang_vel_z_lin | 1.0 | scale 1.5 |
| directional_progress | gpr.directional_progress | 1.0 | cap min(6.0, 1.05 cmd) |
| off_direction | gpr.off_direction_penalty | -0.5 | dead zone 0.1, max 1.5 |
| sprint_speed | xr.sprint_speed | 1.0 | cmd >= 3.5: (v - 3) clamped at 3 |
| stance_retraction | xr.stance_retraction | 0.5 | x g |
| wheel_air_time | xr.wheel_air_time | 0.3 | x g, clamp 0.25 s |
| bound_gait | xr.bound_gait | 0.25 | x g |
| wheel_overspeed | xr.wheel_overspeed | -0.005 | per rad/s over 44 |
| lin_vel_z | gpr.lin_vel_z_l2 | -2.0 | x (1 - 0.9 g) |
| ang_vel_xy | gpr.ang_vel_xy_l2 | -0.05 | x (1 - 0.8 g) |
| flat_orientation | xr.orientation_command_terrain_relative | -2.5 | sensor_names (), x (1 - 0.5 g) |
| base_height | xr.base_height_command | -5.0 | base_clearance sensor, max_error 0.3, x (1 - 0.5 g) |
| joint_torques | gpr.joint_torques_l2 | -2e-5 | legs |
| joint_torque_rate | gpr.joint_torque_rate_l2 | -5e-8 | |
| joint_pos_limits | gpr.joint_pos_limits | -1.0 | legs |
| action_rate | xr.action_rate_l2_term | -0.08 | Pos_* terms, x (1 - 0.5 g) |
| smoothness | xr.smoothness_term | -0.04 | Pos_*, x (1 - 0.5 g) |
| wheel_action_rate / _smoothness | xr.action_rate_l2_term / smoothness_term | -0.01 / -0.005 | Vel_* |
| wheel_air_dwell | xr.wheel_air_dwell | -1.0 | grace 0.01, ramp 0.04, relax_max 0.9, vy_ref 0.4, stall_relax 0.8 (+0.5 s hold), riser_relax 0.8, x (1 - g) |
| wheel_contact_cycles | xr.wheel_touchdown_rate | -0.005 | per touchdown, riser_relax 0.8, x (1 - g) |
| soft_landing | gpr.soft_landing | -2e-3 | per N of peak force at first contact, cmd thr 0.12 |
| ground_reaction_force_moving | xr.ground_reaction_force_when_moving | -2e-5 | ref 100 N, max_excess 150 |
| joint_deviation_hip | gpr.joint_deviation_l1 | -0.10 | hips |
| joint_pos_penalty | xr.joint_pos_penalty | -0.50 | stand x3, riser_relax 0.6, x (1 - 0.9 g) |
| stand_still | gpr.stand_still | -0.5 | |
| no_command_motion | xr.no_command_base_velocity | -5e-3 | wheels included |
| wheel_slip | xr.wheel_slip | -0.05 | lateral_only=True |
| energy_eff | xr.cot_efficiency | +0.5 | cot_scale 0.4, x (1 - g) |
| leg_terrain_contact | gpr.undesired_load_bearing_contacts | -1.0 | thr 5 N |
| self_collision | xr.contact_count | -1.0 | |
| riser_lift / riser_push / pair_double_lift | xr.* | +1 / -1 / -1 | stair flag |
| terrain_rise | xr.terrain_rise | +3.0 | per 10 cm |
| heading_hold | xr.heading_hold | -0.5 | straight commands |

Earlier stages (from `CHANGES.md`): Phase2 raised the forward kernel `std_max` to 1.6 and added the linear yaw/lateral terms (section 6); Stage 1 added `energy_cot` (-0.05, later replaced), `wheel_slip` lateral-only, `joint_torque_rate`, `joint_pos_limits`, and found that the **full** slip form "charges `v_fwd - omega*R`, which is how leg-assisted propulsion shows up ... after 800 iterations with full slip + energy -0.1 that gait was gone (3.08 m/s)" (Stage 1, "Wheel scrub"); Stage 2 swapped the linear CoT penalty for the bounded `cot_efficiency` bonus because "the linear penalty could always be lowered by going slower"; Stage 5 added the sprint lane and the clock-free stride terms. Measured outcome of stage 5 (`runs/p3_s5b/README.md`): 4.55-4.65 m/s steady at a 5 m/s command in sim2sim, "wheels ~37 rad/s, axles lift 1/3 of the time", 100 m in 22.44 s.

### 1.4 PPO configuration today (`rl_cfg.py`)

`_PPO_CFG` (76-89): `value_loss_coef 1.0`, clipped value loss, `clip_param 0.2`, `entropy_coef 0.01`, `num_learning_epochs 5`, `num_mini_batches 8`, `learning_rate 1e-3`, `schedule "adaptive"` with `desired_kl 0.01` (rsl_rl `ppo.py:246-249` clamps the lr to [1e-5, 1e-2], x/1.5 when KL > 0.02, x1.5 when KL < 0.005), `gamma 0.99`, `lam 0.95`, `max_grad_norm 1.0`. Actor/critic MLP (512, 256, 128) ELU, `obs_normalization False`, Gaussian head `init_std 1.0`, `std_type "scalar"` (one std per action dim, rsl_rl `distribution.py:147-187`), `std_range (1e-6, 4.0)` (98-144). `num_steps_per_env` 100 base, **24** for phase1/2/3 (169-179), `max_iterations 5000`, `clip_actions 100`. Phase2 (`dhav1w_phase2_ppo_runner_cfg`): `EstimatorMLPModel` actor (+3 velocity-estimate inputs, estimator lr 1e-3), entropy 0.005, std cap 0.6. Phase3 stage >= 2: entropy 0.003, std cap 0.5; stage >= 4: `actor.mirror True`; stage 8: entropy 0.001, std cap 0.4 (233-274). Stage 5 trained with 2048 envs (`runs/p3_s5b/README.md`).

### 1.5 Sensors available to rewards

- `wheels_ground_contact` (`env_cfgs.py:132-144`): the four `*_wheel_collision` geoms vs terrain, `reduce="netforce"`, `num_slots=1`, `track_air_time=True`, `history_length=4` (one per physics substep). Fields: `found`, `force [B,4,3]`, `force_history [B,4,4,3]`, `current_air_time`, `last_air_time`, `current_contact_time`, `last_contact_time` (mjlab `contact_sensor.py:208-215`), plus `compute_first_contact(dt)` / `compute_first_air(dt)` (374-390). Wheel order FL, FR, RL, RR.
- `foot_terrain_patch` (`phase1_env_cfg.py:453-466`): `TerrainHeightSensorCfg` on the four `*_axle` sites, `GridPatternCfg(size=(0.2, 0.2), resolution=0.1)` = 3 x 3 rays elevated 2 m, `ray_alignment "yaw"`, `reduction "none"` -> `.data.heights [B, 4, 9]` = axle z minus terrain hit z; the centre ray is index 4 (`P // 2`, as the critic's `foot_terrain_height_history` and the tag's `wheel_clearance` read it). **Clearance of the wheel bottom = heights[..., 4] - 0.086** (the axle sits one radius above the contact; `env_cfgs.py:28-33`).
- `base_clearance` (`phase2_env_cfg.py:157-170`): mean clearance under the base (0.4 x 0.2 m grid).
- `leg_terrain_contact`, `self_contact` (`phase3_env_cfg.py:283-307`), `trunk_ground_touch` (termination).
- Critic obs group (414-d, `phase1_env_cfg.py:23-32`) already carries `base_lin_vel x2`, height scan, wheel air time, contact flags and forces, and the foot terrain history.

### 1.6 Deploy contract pieces the teacher must respect

Actions: eight per-leg terms `Pos_FL, Vel_FL, ..., Pos_RR, Vel_RR` (`env_cfgs.py:168-191`), flat order `[FL_h, FL_t, FL_c, FL_w, FR_..., RL_..., RR_...]`; a leg target is `q = q_default + scale * a` (`actions.py:157`, scales 0.125 / 0.25), a wheel target is `omega = 5.0 * a` clipped to +-45. Actor obs: 60-d frame `[command 3, base_ang_vel 3 (x0.25), projected_gravity 3, joint_pos 16 (wheels zeroed), joint_vel 16 (x0.05), actions 16, pose_commands 3]` x 6 frames term-major (`rl_cfg.py:3-7`, `estimator.py:80-89`). The `actor`, `critic`, `estimator_target` groups and the eval scripts stay untouched; a teacher adds **new** groups and command terms only, as the reverted attempt did (`phase3_env_cfg.py` at the tag).

### 1.7 What the reverted attempt (`git tag stage5c-attempt1`) leaves to reuse, and why it failed

Reusable as-is or with small edits (read with `git show stage5c-attempt1:<path>`):
- `mdp/commands.py`: `GaitRow`, `GAIT_TABLE`, `GaitClockCommand` (10-d `[sin, cos] x 4 legs, swing duty, f/4`, phase advanced in place by `freq * step_dt`, zero when |vx_cmd| < `v_on` 3.2, `set_fixed`, `planned_stance`, `lock_now`, metrics `phase_lock_sum/cnt`, `frac_<gait>`).
- `mdp/rewards.py`: `planned_stance(clock)`, `swing_progress(clock)`, `wheel_clearance(env, height_sensor_name, wheel_radius)`, `_clock_on_gate`, `_masked_mean`, `clock_swing_clear` (+1.5, linear 1 - min(|err|/0.10, 1) on a `0.06 sin(pi s)` profile), `clock_swing_unload` (+1.0, `1 - min(F/100, 1)`), `clock_stance_load` (+0.5, `1 - exp(-F^2/25^2)`).
- `rl/distill.py`: `MixedDistillation(Distillation)` with beta-mixed rollouts (beta 1 -> 0 over `beta_iters` 300 updates) and the student's `estimator_loss` added; `rl/teacher.py`: `TeacherMLPModel` with mirror maps over a 377-d group; `rl_cfg.py` diff: `TeacherModelCfg`, `DistillationAlgorithmCfg`, `RslRlDistillationRunnerCfg`, `dhav1w_phase3_student_runner_cfg` (`num_steps_per_env 24`, 1500 it); `scripts/probe_teacher.py`: pinned flat probe with `analyse(vx, found, power, dt, mass, warmup_s, n_falls)` -> mean/peak speed, flight fraction, front-pair strides/s, CoT, falls.
- Fix list already learned: the clock's phase tensor must be updated in place under `inference_mode` (probe crash in `runs/p3_s5c/probe_last.log`); stdout must be UTF-8; the critic must see the clock (`teacher_critic` group).

Why it failed three times (its `CHANGES.md` section, verbatim themes): (1) the warm-started 9799 "stayed 9799" (phase lock 0.50 for 3500 iterations); a contact-match reward "has no local gradient" for a policy whose wheels stay down, and the two dense swing terms had dead zones (`tol 0.03 < h_swing 0.06`; `exp(-F^2/25^2)` flat at 56 N); (2) the first library (swing duty <= 0.5, 2.5-4 Hz) "planned NO flight phase"; (3) warm starting with a fresh Adam state at lr 1e-3 destroyed 9799 within three updates. The report's conclusion is the same: from scratch, with the gait specified from the first iteration ([report](../../reports/Fast%20legged%20gait%20RL%20literature.md), "The training schedule should be from scratch"). The TG changes the problem: **the nominal trajectory already lifts and retracts, so the policy does not have to discover stepping; the rewards only have to stop the residuals from undoing it** (Iscen: "Without PMTG both algorithms fail", Tan: "we can directly control the learned gait by providing an open loop signal", [arXiv 1910.02812](https://arxiv.org/pdf/1910.02812)).

---

## 2. The trajectory generator the reward refers to (exact definitions)

Everything in section 3 is written against these quantities. Leg order FL, FR, RL, RR (the contact sensor order). Phase convention as in the tag's `GaitClockCommand`: leg i is in **planned stance** for `frac(phi + theta_i) < 1 - sw` and in **planned swing** for the rest (`sw` = swing fraction, the paper's `DF_swing`).

**Library** (offsets FL, FR, RL, RR; flight exists only if `sw` exceeds the largest gap between the legs' stance starts, script section B and the tag's docstring):

| row | offsets | sw range | f range (Hz) | flight iff | basis |
|---|---|---|---|---|---|
| driving | 0,0,0,0 | 0 (clock off) | 0 | never | 2601 Table I; used for |vx_cmd| < 3.2 |
| running trot | 0, 0.5, 0.5, 0 | 0.55-0.65 | 3.0-4.0 | sw > 0.5 | Yang 2021 fly-trot 4 Hz / 0.6 ([ar5iv 2104.04644](https://ar5iv.labs.arxiv.org/html/2104.04644)); Cassie swing ratio -> 0.8 at 4 m/s ([arXiv 2508.03070](https://arxiv.org/html/2508.03070)) |
| bound | 0, 0, 0.5, 0.5 | 0.55-0.70 | 3.0-4.0 | sw > 0.5 | Shao bound T 0.3 s, stance 0.4 ([ar5iv 2201.00206](https://ar5iv.labs.arxiv.org/html/2201.00206)); the mirror actor's natural gait (`CHANGES.md` Stage 5) |
| rotary gallop | 0.5, 0.7, 0.2, 0.0 (HOUND RH,LH,RF,LF = 0, 0.2, 0.7, 0.5 re-ordered) | 0.75-0.85 | 3.0-3.5 | sw > 0.7 | HOUND 4.67 m/s gallop, stance 0.11 s of 0.72 s ([arXiv 2409.15780](https://arxiv.org/html/2409.15780v1)) |

**[inferred]** The gallop needs sw >= 0.75 to fly at all (stance starts 0, 0.2, 0.5, 0.7 leave a 0.3 gap); at 3.0 Hz that is a 67-83 ms stance (3-4 policy steps), so it is the stretch row; bound first, trot second.

**Clock**: `phi <- frac(phi + f * 0.02)` per policy step (2601 Eq. 1; the tag's `_update_command`), `f`, `sw`, row sampled per episode (teacher) or pinned (probe, student). Per-leg phase `phi_i = frac(phi + theta_i + dphi_i)` with the policy's **offset** residual `dphi_i` (2601's form, not integrated: "the policy can shift a leg's phase ... but cannot change the gait frequency", [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)); **[inferred]** keep it an offset so the hidden state is only the wall clock, which is what the 6-frame student has to infer. Swing progress `s_i = (phi_i - (1 - sw)) / sw` in [0, 1).

**Nominal axle position** in a gravity-aligned hip frame (yaw zeroed, rotated by roll and pitch, origin at the hip joint, as 2601's "horizontal hip frame"), `x` forward, `z` up:
- rolling speed `v_roll = min(|vx_cmd|, 40 * 0.086 = 3.44)`, retraction speed `v_ret = max(0, |vx_cmd| - 3.44)`, stance time `T_st = (1 - sw) / f`, sweep `L = v_ret * T_st` (0.13-0.23 m at 5-5.5 m/s, script section B);
- stance (`u = (phi_i) / (1 - sw)` in [0,1)): `x = x_nom + L/2 - L u`, `z = -h_b` (h_b = 0.354 m at the default stance; `x_nom` = 0 front, +0.084 rear, from the default FK) -- the axle sweeps backward at `v_ret` while the wheel rolls at hub speed, so the contact-point slip is zero by construction;
- swing: `z = -h_b + h_s * H(s)`, `H(s) = -16 s^3 + 12 s^2` for s <= 0.5, `16 s^3 - 36 s^2 + 24 s - 4` after (2601 Eq. 2 = Lee 2020's Hermite pair, [ar5iv 2010.11251](https://ar5iv.labs.arxiv.org/html/2010.11251)); `x = x_nom - L/2 + L * (1 - cos(pi s)) / 2` (a forward reach that lands at +L/2, replacing the repository's symmetric `-0.05 sin(2 pi s)`); `h_s` ~ U(0.06, 0.10) m per episode (WTW commands 0.03-0.25 m, [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238)).
- lateral `y = +-0.1441` (the abduction lever arm); yaw commands add the skid-steer differential to the wheel command only.

**Nominal wheel speed**: `omega_n = v_roll / 0.086 -+ d * wz_cmd / 0.086` (d = 0.1976; left minus, right plus as in `CHANGES.md` Stage 7) **in stance AND in swing** (pre-spun to the touchdown hub speed; 2601 holds the previous value, which the report flags as the second part of the generator that must change). `omega_n <= 40` by construction, under the 45 rad/s brake point (script section H: 2601's Eq. 3 would ask 58 rad/s at 5 m/s).

**Residual decode** (2601's repository scales were 0.2 / +-1.0 cycle, 0.2 / +-0.3 m, 5.0 / +-40 rad/s; the report says tighten `dphi` to protect gait identity):

| residual | dims | decode | clip | rationale |
|---|---|---|---|---|
| dphi | 4 | 0.05 cycle per unit | +-0.25 cycle | a quarter cycle keeps the row identifiable |
| dp (x, y, z per leg) | 12 | 0.05 m per unit | +-0.15 m | 5 cm per unit of noise; the TG owns the retraction |
| dv | 4 | 2.0 rad/s per unit | +-8 rad/s | enough to brake a wheel at touchdown, not enough to spin past 45 |

**IK** (our links are unequal, so not the Go1 closed form of the repository): with the target in the hip frame `(x, y, z)`, lever `d = +-0.1441` (left +), abduction `theta_a = atan2(y, -z) - atan2(d, sqrt(y^2 + z^2 - d^2))`; in the leg plane `r^2 = x^2 + (sqrt(y^2 + z^2 - d^2))^2`, knee `theta_c = -arccos(clip((r^2 - 0.25^2 - 0.2209^2) / (2 * 0.25 * 0.2209), -1, 1))`, thigh `theta_t = atan2(x, -z') - atan2(0.2209 sin theta_c, 0.25 + 0.2209 cos theta_c)`. Checked against the default pose: front axle (-0.006, -0.354) -> theta_c = -1.444, theta_t = 0.650 (script section A, matches `INIT_STATE` 0.65 / -1.44). Clip the result to the soft joint range (0.9 x the MJCF range).

**Interface with mjlab and rsl_rl** (**[inferred]** design, mirrors 2601's repository which stores the *decoded* motor command as its action history):
- Teacher env: one new action term `TgResidualAction` (20-d raw -> phase offsets, axle residuals, wheel residuals -> TG + IK -> 12 joint targets + 4 wheel velocities applied through the same joint PD / velocity actuators). The teacher PPO's Gaussian is over the 20 residuals (rsl_rl computes `log_prob` on the stored action, so the stored action must be the residual).
- The teacher's `actions` observation and the teacher's `action_rate` term read the **decoded 16-d** command, not the raw residual, so that (a) its observation matches the student's at distillation, and (b) its "previous action" is defined when the student acts.
- The TG + IK decode is a standalone torch function (clock state, twist command, residual -> 16-d in the deploy action units `a_leg = (q - q_default)/scale`, `a_wheel = omega/5`) so the distillation label can be computed outside the env (section 7).

---

## 3. Teacher reward table

### 3.1 Operating points for the magnitudes

- **OP-L** (locked running bound): cmd 5.0, v 4.9, f 3.5, sw 0.6, wheels at 40 rad/s in stance, retraction 0.18 m per stance, two wheels loaded at ~110 N each in stance, clearance within 2 cm of the nominal.
- **OP-S** (the stage-5 skating attractor, measured on 9799 under a clock: "a skating hop, each wheel down about half the time, lock 0.49, 5 % full flight", tag `CHANGES.md`): cmd 5.0, v 4.0-4.6, planned-swing wheels loaded half the time at ~110 N, axle at 0-3 cm, body outrunning the rolling wheels by 0.4-1.2 m/s with the wheels down (contact-point slip).

Speed stack at the stage-5 weights (script section D): ~8.1/step at 4.7 m/s, ~5.5/step at 3.7 m/s; `directional_progress` (pays `min(v, 1.05 cmd, 6)`) and `sprint_speed` (`v - 3`) dominate. HOUND's tracking pays 6 exp(-e^2) ~5.5/step; 2601's 2 exp(-4 e^2) ~1.4/step. The gait guards below are sized so that **skating at 4.6 m/s nets less than running at 4.9**, and running at 4.2 still nets more than skating at 4.0 (section 3.4).

### 3.2 The table

Notation: `C_i` = desired-contact probability of leg i, `mean_sw` / `mean_st` = mean over planned-swing / planned-stance legs (0 when none: the tag's `_masked_mean`); all gait terms are identically 0 in the driving row (no planned-swing leg), which is the clock gate. `g = speed_gate(3.2, 4.2)` keeps the stage-5 relaxations. Weights are per-step `raw*weight`.

| # | term | formula (raw value) | weight | gate | function | OP-L | OP-S |
|---|---|---|---|---|---|---|---|
| **task / speed** | | | | | | | |
| 1 | track_lin_vel_x | exp(-(cmd_x - v_x)^2 / std^2), std = clip(0.4 cmd, 0.1, 2.4) | +1.0 | - | `xr.track_lin_vel_x_percmd_exp` (stage-5 params) | 0.998 | 0.66-0.96 |
| 2 | track_lin_vel_x_lin | clamp(1 - |e|/5, 0, 1) | +0.3 | - | `xr.track_lin_vel_x_lin` | 0.29 | 0.22-0.28 |
| 3 | track_avg_lin_vel_xy | exp on the 1 s EMA, std_max 1.62 | +0.5 | - | `xr.track_avg_lin_vel_xy_percmd_exp` | 0.48 | 0.3-0.45 |
| 4 | track_lin_vel_y, _lin, track_ang_vel_z, _lin | stage-5 unchanged | 1.0 / 1.0 / 1.0 / 1.0 | - | as in 1.3 | ~3.9 | ~3.9 |
| 5 | directional_progress | min(new ground / dt, 1.05 cmd, 6) | +1.0 | moving | `gpr.directional_progress` | 4.9 | 4.0-4.6 |
| 6 | sprint_speed | (cmd >= 3.5) clamp(v - 3, 0, 3) | **0.5 -> 1.0** ramped (sec. 4) | cmd >= 3.5 | `xr.sprint_speed` + iteration ramp (new wrapper, pattern of `terminated_after_iters`) | 1.9 | 1.0-1.6 |
| 7 | off_direction | stage 5 | -0.5 | moving | `gpr.off_direction_penalty` | ~0 | ~0 |
| **gait guards (new, clock-indexed)** | | | | | | | |
| 8 | swing_force | `mean_sw[(1 - C_i) * min(F_i / 100 N, 1)]` with `C_i = Phi(t_i)(1 - Phi(t_i - 0.5)) + Phi(t_i - 1)(1 - Phi(t_i - 1.5))`, `Phi = Normal(0, kappa=0.07).cdf`, `t_i` the duty-warped phase (stance -> [0, 0.5), swing -> [0.5, 1)); `F_i = ||force[:, i]||` from `wheels_ground_contact` | **-4.0** | clock on | new `tg_swing_force`; WTW `tracking_contacts_shaped_force` ([corl_rewards.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py)) with the tag's linear load kernel (`clock_swing_unload`) instead of `1 - exp(-F^2/100)`, which saturates at 30 N | -0.2 (edge leakage, kappa 0.07 = 51 ms of soft edge at 3.5 Hz) | -1.0 (E[(1-C) 1(loaded)] = 0.25 per leg, script C) |
| 9 | stance_slip (contact point) | `sum over wheels in contact of clamp(sqrt((v_fwd,axle - omega R)^2 + v_lat^2), 0, 1.0)` | **-0.5** | contact (force history > 1 N) | **existing** `xr.wheel_slip(lateral_only=False, max_slip=1.0)` (rewards.py:824) replacing the lateral-only stage-5 instance | -0.1 (rolling at hub speed; residual noise) | -0.4 to -1.0 (body outruns grounded wheels) |
| 10 | swing_clearance (phase-indexed, 0.086 offset) | `mean_sw[min(|c_i - z_tg(s_i)| / 0.10, 1)]`, `c_i = heights[:, i, 4] - 0.086` from `foot_terrain_patch` (clamp [0, 0.5]), `z_tg(s) = h_s H(s)` the TG's own Hermite lift | **-1.5** | clock on | tag's `clock_swing_clear` (penalty form, target = the TG profile instead of `0.06 sin(pi s)`); WTW `feet_clearance_cmd_linear` -30 on (target - h)^2 with 0.02 m -> 0.086 m | -0.3 (1-2 cm error) | -0.9 to -1.2 (grounded at mid-swing: 0.6-0.8 of the swing) |
| 11 | stance_load | `mean_st[C_i (1 - exp(-F_i^2 / 25^2))]` | **+0.5** | clock on | tag's `clock_stance_load` | +0.5 | +0.3 |
| 12 | phase_lock (metric, not reward) | fraction of legs with (F_i > 10 N) == planned stance, over clock-on steps | 0 | - | tag's `GaitClockCommand.lock_now` -> `Metrics/gait_clock/phase_lock_sum/cnt` | ~0.9 | 0.49 |
| **residual penalties (new, split by type; 2601's single -0.3 ||a|| would charge -0.5/step from noise alone, script E)** | | | | | | | |
| 13 | res_phase | `sum_i |a_raw,dphi_i|` (raw units; 1 unit = 0.05 cycle) | -0.05 | - | new `action_l1_term(action_term_names, cols)` (sibling of `action_saturation_l2_term`) | -0.08 (noise, std 0.5) | up to -1.0 at the +-0.25 clip |
| 14 | res_foot | `sum |a_raw,dp|` (1 unit = 5 cm) | -0.01 | - | same | -0.05 (noise) | -0.24 for a 10 cm offset on all 12 |
| 15 | res_wheel | `sum |a_raw,dv|` (1 unit = 2 rad/s) | -0.01 | - | same | -0.02 | -0.1 at +-5 rad/s on all four |
| 16 | action_rate (decoded 16-d) | `sum (a_t - a_{t-1})^2` on the decoded joint targets / wheel targets in deploy units | -0.03 x (1 - 0.5 g) | - | `xr.action_rate_l2_term` on the decoded term (the term exposes decoded columns) | -0.3 (dominated by noise 2 sigma^2 per dim; falls with sigma) | same |
| 17 | smoothness (decoded) | `sum (a_t - 2 a_{t-1} + a_{t-2})^2` | -0.01 x (1 - 0.5 g) | - | `xr.smoothness_term` | -0.3 | same |
| **body / regularisers (stage-5 values unless noted)** | | | | | | | |
| 18 | lin_vel_z | v_z^2 | -2.0 x (1 - 0.9 g) | - | `gpr.lin_vel_z_l2` via `speed_relaxed` (keep weak: MIT -0.04/step, EPFL -2 dt, HOUND -4 x 0.8 all kept v_z) | -0.02 (vz 0.3) | -0.02 |
| 19 | ang_vel_xy | ||w_xy||^2 | -0.05 x (1 - 0.8 g) | - | stage 5 | -0.01 to -0.05 (bound pitch rate) | same |
| 20 | flat_orientation | ||g_xy - g_target||^2 | -2.5 x (1 - 0.5 g) | - | stage 5 | -0.02 to -0.1 | same |
| 21 | base_height | (clearance - 0.44)^2 clamped 0.3 | -5.0 x **(1 - g)** | off at speed | stage 5 with `_relax 1.0` (**no height tracking at speed**: it "opposes the vertical excursion that stride length requires", [report](../../reports/Fast%20legged%20gait%20RL%20literature.md); Rapid Locomotion's -0.6 (h - 0.30)^2 was added only because the body sank) | 0 | 0 |
| 22 | joint_torques | sum tau^2 (legs) | -2e-5 | - | stage 5 | -0.03 | -0.03 |
| 23 | joint_torque_rate | sum (dtau/dt)^2 | -5e-8 | - | stage 5 | -0.05 | -0.05 |
| 24 | joint_pos_limits | soft-limit excess (legs) | -1.0 | - | stage 5 | ~0 (IK clips to the soft range) | ~0 |
| 25 | joint_pos_penalty | ||q - q_default|| | -0.5 x **(1 - g)** | off at speed | stage 5 with `speed_relax 1.0` (the TG defines the running pose) | 0 | 0 |
| 26 | joint_deviation_hip | sum |q_hip - q0| | -0.10 | - | stage 5 | -0.01 | -0.01 |
| 27 | soft_landing | peak force at first contact, `max_force 300` | -1e-3 x (1 - 0.5 g) | moving | `gpr.soft_landing` (stage 5 is -2e-3 uncapped: 14 touchdowns/s x 300 N x 2e-3 = -0.17/step, a tax on stepping) | -0.08 | -0.1 |
| 28 | ground_reaction_force_moving | sum max(0, |F_i| - 100)^2 clamped 150 | -2e-5 | moving | stage 5 | -0.01 | -0.01 |
| 29 | wheel_air_dwell, wheel_contact_cycles | stage 5 | -1.0 / -0.005 x **(1 - g)** | off at speed | stage 5 (already x (1 - g)); keep for the driving row | 0 | 0 |
| 30 | wheel_overspeed | sum max(0, |omega| - 44) | -0.005 | - | `xr.wheel_overspeed` | 0 | 0 |
| 31 | energy_eff | K_track exp(-CoT/0.4) | +0.5 x **(1 - g)** | off at speed (run 1); `_relax 0.5` in the energy pass | stage 5 (AER: "a strong energy term collapses top speed", [arXiv 2403.20001](https://arxiv.org/html/2403.20001v2)) | 0 | 0 |
| 32 | stand_still, no_command_motion, leg_terrain_contact, self_collision | stage 5 | -0.5 / -5e-3 / -1.0 / -1.0 | - | stage 5 | ~0 | ~0 |
| 33 | stairs pack (riser_*, terrain_rise, heading_hold) | stage 5 | as stage 5 | riser flag | keep only if the stairs column is in the teacher's terrain mix (section 4, option B) | 0 | 0 |

**Dropped from stage 5**: `bound_gait` (+0.25 g; clock-free pair sync conflicts with the trot/gallop rows and pays 0 until a gait exists), `wheel_air_time` (+0.3 g; 0.02/step at running cadence, superseded by #8), `stance_retraction` (+0.5 g; the TG produces the retraction nominally and #9 polices the mechanism -- **[inferred]** keeping it would pay for skidding too), `wheel_slip` lateral-only (replaced by #9). Not added: a Raibert footstep term (the TG's forward reach already lands at +L/2 and #14 prices deviations from it), any air-time bonus (the legged_gym `(t_air - 0.5)` form is net negative at 3-4 Hz, [report](../../reports/Fast%20legged%20gait%20RL%20literature.md) "Terms that produce flight"), any flight reward (flight follows from sw > 0.5, Siekmann/WTW/HOUND).

### 3.3 Why these three guards and not a contact-match term

The tag's run-1 `clock_gait` paid a planned-stance wheel for load and a planned-swing wheel for no load, mean of four: 0.5 for any contact pattern, zero gradient (its `CHANGES.md`). #8 keeps only the swing half (WTW: `c_swing,frc = -1`, `c_stance,frc = 0`, Siekmann [ar5iv 2011.01387](https://ar5iv.labs.arxiv.org/html/2011.01387)), which is a pure penalty that a locked gait drives to the kappa edge leakage and a skating gait cannot buy off; #10 is the dense kinematic timing signal (WTW clearance -30, the term the report identifies as "what actually links commanded gait to foot motion"); #11 stops the degenerate solution "hop all four" (tag rationale). With the TG in the loop these are guards, not teachers: at OP-L they cost ~0.1/step in total.

### 3.4 Net per-step totals (script section D plus the table)

| operating point | speed stack | guards | residual + noise | body | net |
|---|---|---|---|---|---|
| OP-L running 4.9 m/s | 8.6 | -0.1 | -0.75 | -0.3 | **~7.4** |
| running but slow, 4.2 m/s | 7.0 | -0.1 | -0.75 | -0.3 | ~5.9 |
| OP-S skating 4.6 m/s | 7.9 | -2.4 | -0.4 | -0.3 | ~4.8 |
| OP-S skating 4.0 m/s | 6.4 | -2.4 | -0.4 | -0.3 | ~3.3 |

So running wins even where it is no faster, by ~2/step, and the margin comes from the guards (not from the residual penalties: cancelling an 8 cm lift costs only ~0.06/step under #14, so **the residual penalty cannot protect the gait; the guards must**). If the trained teacher still sits at phase lock < 0.8 while `sprint_speed` rises, the guards are being bought off: double #8 and #10 or switch to the gate in 3.5.

### 3.5 Multiplicative container versus mjlab's additive sum, and how to emulate it

Walk These Ways' released code computes `rew_buf = rew_buf_pos * exp(rew_buf_neg / sigma_rew_neg)` with `sigma_rew_neg = 0.02` ([legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py)), i.e. 50 x r_aux in the exponent, so two fully violated contact terms (2 x -0.08 per step) multiply the task reward by exp(-8): "contact shaping is in practice a hard gate" that "cannot be bought off" (notes, Q2 inferences). Ji 2022 and HOUND use the gentler `r_pos * exp(0.2 r_neg)` ([ar5iv 2202.05481](https://ar5iv.labs.arxiv.org/html/2202.05481)). mjlab's `RewardManager.compute` is a weighted sum with no hook for a product (`reward_manager.py:116-133`).

Emulation inside the existing manager: one wrapper reward function in the style of `speed_relaxed` (dotted inner names), e.g. `gait_gated(env, _task: tuple[str, ...], _task_w: tuple[float, ...], _aux: tuple[str, ...], _sigma: float, **params)` returning `sum_k w_k task_k(env) * exp(-sum_j aux_j(env) / sigma)` with the aux terms in [0, 1] (#8, #9 / 1.0, #10), registered at weight 1.0 in place of the task terms #1-6; `sigma = 0.25` makes one fully violated guard exp(-4) = 0.018 and the OP-S violation (~1.25 summed) exp(-5) = 0.007, matching WTW's severity. Because weight-0 terms are skipped by the manager, the guards must additionally be registered at a small weight (e.g. -1e-3) or exposed through a metrics term to stay visible on TensorBoard. Recommendation: **additive first** (every term logged, magnitudes above are sized for it); the gate is the fallback if the policy buys the guards off.

---

## 4. Curriculum (from scratch)

**Existing machinery and what the literature did**: our forward cap is a fleet-wide scalar raised by an exam on the flat column (`speed_from_tracking`, `curriculums.py:133-265`: raise by 0.1 when `rel_err < 0.20` or `abs_err < 0.15`, `abs_err < 0.35`, `fall_frac < 0.08` over >= 200 episodes / 50k at-cap steps, cooldown 480 steps; lower on `rel_err > 0.40`, `abs_err > 0.50` or falls > 0.20; `x_max 4.0`, reverse capped 1.0); lanes on the command term (`commands.py:331-460`): standing 15 %, at-cap 25 % (`atcap_band_frac 0.10`), probe 10 %, axis-only 15 %, heading 30 %, and the stage-5 **sprint lane** `rel_sprint_envs 0.7` on `sprint_terrains ("flat", "random_rough")` with `sprint_range (3.5, 6.0)` independent of the cap, never certifying (`phase3_env_cfg.py:409-413`). Rapid Locomotion instead expands a grid of 0.4 m/s bins from +-0.6 m/s, adding +0.2 weight to every bin within +-0.5 of a bin whose episode-mean tracking exceeded 0.8 (linear) and 0.5 (angular) of the maximum ([curriculum.py](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym/envs/base/curriculum.py)); WTW additionally requires both contact terms > 0.90 before expanding ([train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)); HOUND widened U(-0.3, 1.5) -> U(-1.4, 7.0) m/s "progressively", continued 25 % of episodes from the previous terminal state (command change <= 2 m/s), started the rest from standstill with the command ramped over 1 s, and "increased gradually" the tracking weights ([arXiv 2312.17507](https://arxiv.org/html/2312.17507)). **[inferred]** Our scalar exam plus lanes is the box-adaptive relative of the grid; its weakness (the grid would fix) is that y/yaw are not expanded jointly with x, which matters less for a sprint teacher.

**Recipe**:
1. Start: `x_min 0.5`, exam `x_max 4.0` (rolling cannot certify above ~3.9, `phase3_env_cfg.py:386-390`), `rel_sprint_envs 0.0` for the first phase. The TG's driving row (clock off) covers |vx_cmd| < 3.2 from iteration 0, so the early policy learns rolling, turning and standing with a residual on a nominal pose (2601's driving gait).
2. **Switch the sprint lane on when the cap reaches 3.0 m/s** (a one-line curriculum term that sets `cfg.rel_sprint_envs = 0.7` once `env._xt_speed_cap_x >= 3.0`), and let the lane's upper bound trail the fleet: `sprint_range = (3.5, min(6.0, cap_sprint))` where `cap_sprint` starts at 4.5 and is raised by 0.25 whenever the sprint-lane mean speed (`metrics["sprint_v_sum"] / ["sprint_cnt"]`, `commands.py:176-177, 492-493`) over a window is within 0.5 m/s of `cap_sprint` with sprint falls < 0.2 -- HOUND's progressive widening applied to the lane (requires a small `commands.py` change: read the range from an env attribute instead of the cfg constant). Below 3.2 m/s the clock stays off, so the running rows are sampled only on sprint envs.
3. **Gait sampling** per episode on sprint envs: bound 0.5, running trot 0.3, gallop 0.2 (binary offsets, no interpolation: Siekmann's "fusion of all the different commanded gaits" and WTW's `binary_phases = True`, [ar5iv 2011.01387](https://ar5iv.labs.arxiv.org/html/2011.01387), [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)); `f`, `sw`, `h_s` uniform in the row ranges; the clock phase starts at U(0, 1) (Lee 2020).
4. **Tracking-weight ramp** (HOUND): `sprint_speed` weight 0.5 until iteration 1500, linear to 1.0 by 2500, through an iteration-gated wrapper (`common_step_counter // num_steps_per_env`, the `terminated_after_iters` pattern). `directional_progress` keeps its 1.05 cmd cap from the start (it already scales with the command, which is the per-command form of "raising tracking as speed rises"). The per-command kernel std (`clip(0.4 cmd, 0.1, 2.4)`) does the same for the exp term.
5. **Episode continuation**: mjlab resets to the spawn keyframe. The nearest existing lever is the base velocity command's `init_velocity_prob` (mjlab `velocity_command.py:101, 295`: spawn with the commanded velocity already applied) -- our command term forbids it together with the probe / at-cap lanes (`commands.py:214-225`), so it would need those lanes off for the sprint envs or a lane-aware mask. HOUND's 25 % continuation from the terminal state would be a new reset event that keeps root and joint state on time-outs; 30 s episodes with 4.5 s resampling already give ~6 command steps per episode, so this is second priority. **[inferred]**
6. Terrain: option A (recommended for the first teacher): flat 0.5, random_rough 0.5 (rough capped 4.5 m/s as stage 5), no stairs / obstacles / slopes -- the teacher's job is the sprint, and the student keeps 9799's low-speed skills through the two-teacher routing in section 7. Option B: the full stage-5 mix with the stairs pack (section 3, #33) and the driving row on stairs -- 2601's trot/walk rows would be needed to climb, which is out of scope for this stage. Pushes (150-250 N x 0.1 s every 5-10 s), payload (-1..+10 kg per episode), yaw moment (+-1.5 N m) as stage 5, pushes switched on from iteration 1000.
7. Go / no-go while training: `phase_lock_sum/cnt` must leave 0.5 within ~500 iterations after the lane switches on and reach > 0.8 by +1500; `Episode_Reward/tg_swing_force` must fall toward its edge-leakage floor (~ -0.2 x sprint share); `sprint_v_sum/sprint_cnt` must pass 4.3 (9799's band) by +2000. If the lock sits at 0.5, the guards are too cheap (section 3.4).

---

## 5. PPO settings for the from-scratch teacher

| setting | stage 5 (baseline, warm starts) | teacher | literature |
|---|---|---|---|
| envs | 2048 (p3_s5b) / 4096 (5c) | **4096** | Rapid Locomotion 4000, WTW 4000, 2601 4096, HOUND 400 x 4 s |
| num_steps_per_env | 24 | **24** (98k transitions/update) | 21-24 (MIT/WTW), 100 (2506.20036) |
| epochs / minibatches | 5 / 8 | **5 / 4** (minibatch ~25k, the WTW/MIT ratio) | 5 / 4 |
| lr | 1e-3 adaptive, KL 0.01 (clamp [1e-5, 1e-2]) | **1e-3 adaptive, KL 0.01** (from scratch there is no basin to protect; the 5c lesson "lr 1e-4 for warm starts" does not apply) | 1e-3 adaptive (MIT, WTW, HIMLoco) |
| entropy_coef | 0.003 (stage >= 2), 0.001 (stage 8) | **0.01** until the gait locks, then 0.003 | 0.01 (MIT, WTW, HIMLoco, Rudin), 0.005 (Miki), 0.001 (ANYmal-wheels), 0.004 (STL) |
| init_std / std_range | 1.0 / cap 0.5 | **1.0 / (1e-6, 1.5)** on all 20 residual dims (the cap existed to close the wheel free-entropy channel at scale 5; the dv residual at scale 2 and clip +-8 has no such channel); expect legs to settle at 0.3-0.5 | MIT/WTW std 1.0 initial; RMA "kept above 0.2" |
| gamma / lambda / clip / grad norm | 0.99 / 0.95 / 0.2 / 1.0 | same | same everywhere |
| networks | actor (512, 256, 128) ELU, critic same | actor on the teacher obs group (section 7: 360 + true velocity 3 + contacts 4 + clock 10 + nominal wheel speed 4 + sw, f = 383-d), critic on `teacher_critic` (414 + clock); no estimator (the teacher sees the true velocity, tag design) | WTW (512, 256, 128); HOUND (256, 128, 64) |
| mirror | on (stage >= 4) | **on** for the teacher (a mirrored gallop is the other-lead gallop, tag `teacher.py`); the TG's row offsets must be mirrored with the obs | - |
| iterations | 2000-2500 per stage | **4000-6000** (393-590 M samples, script G) | MIT 4000 it / 400 M; 2601 4000 epochs; HOUND 6 h |
| episode / resample | 30 s / 4.5 s | same | 2601 20 s; HOUND 4 s; WTW 10 s resample |

---

## 6. Probe protocol and gate (per gait)

Tool: adapt the tag's `scripts/probe_teacher.py` (`git show stage5c-attempt1:scripts/probe_teacher.py`): mjlab play env on flat ground, 32 envs, no noise / pushes / resampling, forward command pinned, every env on one `(gait, f, sw)` via `GaitClockCommand.set_fixed`, 10 s per setting after a 5 s warm-up; it already reports `mean_v`, `peak_v` (0.5 s moving average), `flight_frac` (no wheel in contact), `strides_per_s` (front-pair touchdown onsets), `cot` (`sum max(0, tau qdot) / (m g v)`), falls, `lock`. Add: per-wheel duty `= mean(contact_i)` and the planned `1 - sw`; planned flight `max(0, 2 sw - 1)` (2-beat rows); mean contact-point slip (#9 raw value) and mean wheel speed.

Grid: rows {trot, bound, gallop} x f {3.0, 3.5, 4.0} (gallop 3.0, 3.25, 3.5) x sw {row mid, row max} x cmd {5.0, 5.5, 6.0} x payload {0, 10 kg} = 108 settings, ~20 min on the laptop at 32 envs (the tag's probe ran one setting in well under a minute).

Gate per row (mjlab frame; 9799 under a 3 Hz bound clock read 5.3 m/s in this frame against 4.6 in sim2sim, so the frames differ by ~0.7 m/s):
- speed: `mean_v >= 5.6` at cmd 6 with 0 kg (= about 4.9 in sim2sim, 0.3 above 9799) and `>= 5.3` with 10 kg;
- phase lock >= 0.8 (the tag's threshold) and stride frequency within +-0.3 Hz of the commanded f;
- flight fraction within +-0.10 of the planned `2 sw - 1`; per-wheel duty within +-0.10 of `1 - sw`;
- falls 0 of 32 over 10 s (sim), peak |pitch| < 45 deg;
- mean contact-point slip < 0.3 m/s.
Selection (tag rule kept): the fastest row; among rows within 0.15 m/s of it the lowest CoT. Record `(gait, f, sw, h_s)` for the student. If no row passes the speed line but one is phase-locked above 5.3, run the energy pass (`energy_eff _relax 0.5`, ~1000 iterations) and re-probe before deciding; if none is locked, the teacher is not following its own TG and the guards or the residual clips are wrong (section 3.4), not the library.

---

## 7. Distillation recipe

**Labels.** The student outputs the 16-d deploy action; the label for a visited state is the teacher's **deterministic decoded command in deploy units**: `a_leg = (q_target - q_default) / scale` (hip 0.125, thigh/calf 0.25), `a_wheel = omega_target / 5.0`, computed by the standalone TG + IK decode from (clock state, twist command, teacher mean residual) -- what 2601's repository stores as its action history ([policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)). In rsl_rl's `Distillation.act` the label is `self.teacher(obs)` (`distillation.py:95-99`), so the "teacher" handed to the algorithm is a wrapper module `TeacherDecoded(obs) -> 16-d` around the residual MLP + decode; the env is the **student** env (16-d action terms, unchanged actor group) with the clock command term running (not observed by the student) and the teacher obs group added.

**Two teachers, routed by the command** (**[inferred]**, keeps the PS envelope without a full-envelope TG teacher): for envs with |vx_cmd| >= 3.2 (clock on) the label comes from the TG teacher; for every other env it comes from `runs/p3_s5b/model_9799.pt` (the current actor, a plain function of the 360-d obs). The student is initialised from 9799 (same architecture, `EstimatorMLPModel`, mirror on), so below 3.2 m/s the regression starts at zero loss and the stairs / push / payload behaviour is retained; above it the student learns the running gait. Terrain for distillation: the full stage-5 mix (stairs capped 1.0 m/s, clock off there).

**DAgger mixing.** rsl_rl's `Distillation` is pure student-rollout DAgger (student acts stochastically, teacher labels; no beta), as Lee 2020 ("training data is generated by rolling out trajectories by the student policy", [ar5iv 2010.11251](https://ar5iv.labs.arxiv.org/html/2010.11251)) and Miki 2022. Use the tag's `MixedDistillation` (`rl/distill.py`): beta = max(0, 1 - updates/300) probability per env of stepping with the teacher's action, label always the teacher's; the student's `estimator_loss` added at weight 1.0 so the velocity estimator tracks the running dynamics. One (gait, f, sw, h_s) from the probe is pinned for the whole distillation (`clock_mode "fixed"`), because a stateless student can only reproduce one clock per command and the report's identifiability argument says the 120 ms window must pin the phase.

**Settings** (rsl_rl defaults `distillation.py:36-40`: epochs 1, `gradient_length 15`, lr 1e-3, no grad clip, MSE):

| knob | value | source |
|---|---|---|
| loss | MSE (Huber if the label distribution is heavy-tailed at touchdowns) | rsl_rl supports only these two (`distillation.py:84-91`) |
| lr | 5e-4, constant (rsl_rl has no scheduler) | Lee 2020 5e-4 (Table S8), PLANC 5e-4 ([arXiv 2601.06286](https://arxiv.org/html/2601.06286)), IsaacLab G1 1e-3 ([PR 2182](https://github.com/isaac-sim/IsaacLab/pull/2182)) |
| epochs / gradient_length | 5 / 2 | IsaacLab G1 5 / 2; PLANC 10 / 2 (for an MLP student `gradient_length` is only gradient accumulation) |
| num_steps_per_env / envs | 64 / 4096 | IsaacLab 64, PLANC 120; Lee batch 20 000 |
| student std | fixed 0.1 (`learn_std False`), not 9799's checkpoint std (<= 0.4) | PLANC 0.1 (coverage), IsaacLab 0.001 (near-deterministic); the MSE never trains the std |
| beta_iters | 300 | tag design; no published mixing (Lee / Miki / rsl_rl use none) |
| iterations | until `Loss/behavior` plateaus: expect 500-1500 (IsaacLab 300, Lee 4000) | |
| max_grad_norm | 1.0 | tag cfg |
| obs normalisation | off (matches the teacher and 9799) | IsaacLab issue #4118: mismatched normalisation explodes the loss |
| export | `scripts/export_policy_jit.py` reading `student_state_dict` (tag change) -> `final.pt`, `deploy.yaml lin_vel_x` max = measured top speed + 0.3 | tag design I |

Optional PPO polish of the student on the plain stage-5 task (no clock, 16-d actions) with a fresh critic, actor lr 1e-4, entropy 0, std re-initialised to 0.3, clip 0.1, 500 iterations: PLANC did this with std 1.0 / lr 1e-4 / entropy 0.003, Radosavovic with std 0.135 / lr 1e-5 ([arXiv 2410.03654](https://arxiv.org/html/2410.03654)); the fine-tuning literature's warning is that unconstrained PPO drifts the gait (PPF, Parkour-in-the-Wild), so only if the distilled student is within 0.2 m/s of the gate and needs robustness, and only with the stride metrics below re-checked after it.

**Acceptance metrics and how to compute them.** No paper reports stride frequency, duty or flight fraction of a distilled student against its teacher (notes KQ5/KQ8), so this pipeline has to:

- From mjlab (student in the teacher env, clock running but unobserved): `contact_i(t) = ||wheels_ground_contact.data.force[:, i]|| > 10 N` at 50 Hz. Stride frequency `f_hat` = onsets of `contact[:, :2].any(-1)` per second (tag `analyse`); duty_i = mean `contact_i`; flight = mean `~contact.any(-1)`; phase lock = mean over legs of `(contact_i == planned_stance_i)` (tag `lock_now`); pair offset = `(t_td,RL - t_td,FL) * f_hat mod 1` from consecutive first-contact times (`compute_first_contact(dt)` or `last_contact_time` transitions), compared with the row offsets (0.5 for trot / bound).
- From sim2sim (`scripts/top_speed.py:36-66`): airborne_i = `wheel_z_i > 0.086 + 0.03`, flight = all four airborne, strides = flight onsets per second, `mean_v` over the second half, `wheel` = mean |wheel speed|; add duty_i = mean(~airborne_i) and front-pair onsets to `analyse`.
- Pass criteria (student vs the probe row): `|f_hat - f| <= 0.3 Hz`; `|duty_i - (1 - sw)| <= 0.10` on all four; `|flight - (2 sw - 1)| <= 0.10`; phase lock >= 0.75 (the teacher's minus 0.05); speed retention `mean_v >= teacher - 0.2` at cmd 5 and 5.5 in mjlab, and in sim2sim `mean_v >= 4.9` at cmd 5-6 with 0 and 10 kg, 100 m < 22.4 s (9799's time), falls 0; plus the transition tests the identifiability argument singles out: command steps 0 -> 5, 5 -> 0, 5 -> 3 (clock off) and a 10 s zero-command hold with `stance_contact_when_still` ~0 (no stepping at rest); and the unchanged battery (`scripts/test_suite_dhav1w.py`, `eval_obstacle_course.py`, `eval_course_dhav1w.py`).
- Predicted failure mode to look for: an averaged pronk-like compromise at symmetric states rather than a drifting clock (notes KQ8); remedy order: larger student std during DAgger (0.2), a GRF-slaved teacher clock, then history 10 (allowed by the README per the tag design).

---

## 8. Open questions

1. Whether a 2-beat running gait at 3-4 Hz with 0.13-0.23 m of retraction can deliver 1.1-2 m/s of hub-relative push with the 40 / 80 N m leg actuators on 22.9 kg (Mini Cheetah torque density 1.9 N m/kg vs ours 40/22.9 = 1.75 at the hip): the probe answers it; nothing published does.
2. The gallop row needs sw >= 0.75 to fly; at 3 Hz that is a 3-4 step stance. Whether PPO can time that at 50 Hz is open (HOUND ran its gallop at 100 Hz).
3. `init_velocity_prob` is incompatible with the probe / at-cap lanes in `commands.py:214-225`; HOUND-style continuation needs either a lane mask or a new reset event.
4. The teacher obs group width (383 in section 5) differs from the tag's 377 (adds the nominal wheel speeds and the row's sw, f, as 2601's 18-d gait state does); the student never sees it, so the choice is free, but `make_teacher_init.py` no longer applies (from scratch).
5. Whether the two-teacher routing leaves a seam at 3.2 m/s (9799 rolls, the TG teacher runs): the 4.5 s resample means the student sees command steps across it; the transition tests in section 7 are the check.
6. The probe speed line (5.6 mjlab = ~4.9 sim2sim) assumes the 0.7 m/s frame offset measured on 9799 carries over to a running gait; confirm with the student in sim2sim before trusting it.
