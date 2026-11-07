# Turning, heading-drift and lateral stability at speed in RL locomotion (legged + wheeled-legged)

Scope: command design (heading vs yaw-rate), reward terms with exact weights, speed x yaw-rate command curricula, roll stabilisation in fast turns, observation design, drift in mirror-augmented policies, and cornering physics. Relevance target: DHAV-1W (12 PD leg joints + 4 driven wheels, PPO + mirror augmentation, MuJoCo Warp train / CPU MuJoCo eval, 5.1 m/s bounding; drifts 1.08 m sideways over ~18 stair steps with zero steer command; falls at a corridor turn at 2-3 m/s; never trained turning above ~3 m/s; commands vx, vy, yaw-rate only).

Source-quality note: the code facts below come from raw GitHub files I fetched and grepped (legged_gym, Isaac Lab v2.1.0 / main, mjlab main, unitree_rl_gym, walk-these-ways, extreme-parkour). Paper facts come from arXiv HTML full text unless marked "(search snippet only)". Those came from search-engine summaries and were not checked against the full text.

---

## Q1. How do legged_gym / Isaac Lab / Unitree RL Gym / mjlab implement heading commands, and does heading feedback reduce drift?

### Takeaway
All four frameworks use the same pattern. They sample a world-frame target heading at each resample. Every control step they turn it into a yaw-rate command with a clipped proportional controller, `yaw_cmd = clip(k * wrap_to_pi(heading_target - heading), ang_vel_min, ang_vel_max)`, with k = 0.5 in legged_gym, Isaac Lab and mjlab (0.8 in Extreme Parkour). The policy never sees the heading itself. It only sees the resulting yaw-rate command, so heading feedback reaches it through the command channel. This closes the loop on heading, but only proportionally. It does not close the loop on lateral (cross-track) position.

### Cited Findings
**legged_gym (ETH RSL), exact code**
- Heading-to-yaw P controller, run every step in `_post_physics_step_callback`. [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
  ```python
  if self.cfg.commands.heading_command:
      forward = quat_apply(self.base_quat, self.forward_vec)
      heading = torch.atan2(forward[:, 1], forward[:, 0])
      self.commands[:, 2] = torch.clip(0.5*wrap_to_pi(self.commands[:, 3] - heading), -1., 1.)
  ```
- `_resample_commands` samples vx and vy uniformly. In heading mode it samples `commands[:,3]` (heading) uniformly instead of the yaw rate. It then zeroes small planar commands with `self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)`. [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
- Default config: `num_commands = 4`, `resampling_time = 10.` s, `heading_command = True`, `curriculum = False`, `max_curriculum = 1.`. Ranges: `lin_vel_x = [-1.0, 1.0]`, `lin_vel_y = [-1.0, 1.0]`, `ang_vel_yaw = [-1, 1]`, `heading = [-3.14, 3.14]`. [legged_robot_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py)
- The built-in command curriculum touches only vx. If the mean episode `tracking_lin_vel` is above 0.8 x its max, `lin_vel_x` widens by 0.5 on each side, up to `max_curriculum`. The yaw range is never widened and is not coupled to speed. [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
- The observation includes `self.commands[:, :3] * self.commands_scale` (vx, vy, yaw rate) only. Index 3, the heading target, is excluded. So the policy sees heading only as the P-controller output. [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
- Other obs: base lin vel (x2.0), base ang vel (x0.25), projected gravity, joint pos/vel, last actions. Noise scales: lin_vel 0.1, ang_vel 0.2, gravity 0.05, dof_vel 1.5, dof_pos 0.01. [legged_robot_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py)

**Unitree RL Gym** (a fork of legged_gym)
- The base config keeps `heading_command = True`, `resampling_time = 10.`, `lin_vel_x = [-1.0, 1.0]`, `ang_vel_yaw = [-1, 1]`, `heading = [-3.14, 3.14]`, `tracking_ang_vel = 0.5`, `ang_vel_xy = -0.05`, `orientation = -0.`. The go2 config overrides none of these (grep found no matches). [unitree_rl_gym base cfg](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/base/legged_robot_config.py), [go2_config.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/go2/go2_config.py)

**Isaac Lab (`UniformVelocityCommand`)**
- `_resample_command` samples vx, vy, wz and `heading_target ~ U(ranges.heading)`. It also sets `is_heading_env = U(0,1) <= rel_heading_envs` and `is_standing_env = U(0,1) <= rel_standing_envs`. [velocity_command.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/envs/mdp/commands/velocity_command.py)
- `_update_command` (every step) computes `heading_error = wrap_to_pi(heading_target - robot.data.heading_w)`. The yaw command is `clip(heading_control_stiffness * heading_error, ranges.ang_vel_z[0], ranges.ang_vel_z[1])`, applied only where `is_heading_env`. Standing envs are zero-filled. The logged metrics are `error_vel_xy` (norm) and `error_vel_yaw` (abs). [velocity_command.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/envs/mdp/commands/velocity_command.py)
- Default locomotion task: `resampling_time_range=(10.0, 10.0)`, `rel_standing_envs=0.02`, `rel_heading_envs=1.0`, `heading_command=True`, `heading_control_stiffness=0.5`. Ranges: `lin_vel_x=(-1,1)`, `lin_vel_y=(-1,1)`, `ang_vel_z=(-1,1)`, `heading=(-pi, pi)`. The policy obs uses `velocity_commands = generated_commands` (the 3-D twist), not the heading. [velocity_env_cfg.py v2.1.0](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)

**mjlab (the framework DHAV-1W trains in)**
- Velocity task default: `resampling_time_range=(3.0, 8.0)`, `rel_standing_envs=0.1`, `rel_heading_envs=0.3`, `rel_forward_envs=0.2`, `heading_command=True`, `heading_control_stiffness=0.5`. Ranges: `lin_vel_x=(-1.0, 1.0)`, `lin_vel_y=(-1.0, 1.0)`, `ang_vel_z=(-0.5, 0.5)`, `heading=(-pi, pi)`. [mjlab velocity_env_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/velocity_env_cfg.py)
- The class defaults differ from the task defaults: `heading_command: bool = False`, `heading_control_stiffness: float = 1.0`, `rel_standing_envs = 0.0`, `rel_heading_envs = 1.0`. [mjlab velocity_command.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/mdp/velocity_command.py)
- The resolver computes `heading_error = wrap_to_pi(heading_target - heading_w)` and `yaw = clip(heading_control_stiffness * heading_error, ang_vel_z[0], ang_vel_z[1])`, applied where `is_heading_env`. "Forward" envs get `vx = |vx|.clamp(min=0.3)` and have heading mode turned off. A "world-frame" env lane (`rel_world_envs`) also exists. [mjlab velocity_command.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/mdp/velocity_command.py)

**Extreme Parkour (Cheng et al. 2024), a heading variant with a dead-band and waypoint heading in the obs**
- `self.commands[:, 2] = torch.clip(0.8*wrap_to_pi(self.commands[:, 3] - heading), -1., 1.)` followed by `self.commands[:, 2] *= torch.abs(self.commands[:, 2]) > self.cfg.commands.ang_vel_clip`, a dead-band that zeroes tiny yaw commands. [extreme-parkour legged_robot.py](https://github.com/chengxuxin/extreme-parkour/blob/main/legged_gym/legged_gym/envs/base/legged_robot.py)
- The policy observation does include heading errors to waypoints: `self.delta_yaw = self.target_yaw - self.yaw` and `self.delta_next_yaw = self.next_target_yaw - self.yaw` are concatenated into the obs. `target_yaw = atan2(target_vec)` toward the next waypoint. [extreme-parkour legged_robot.py](https://github.com/chengxuxin/extreme-parkour/blob/main/legged_gym/legged_gym/envs/base/legged_robot.py)

**Position or heading goals instead of velocity commands (heading in obs + heading reward)**
- Chamorro et al. 2024 (legged + wheeled-legged blind stair climbing). The actor obs includes a 2-D goal direction **and a heading error**. Reward `r_face_goal = -|theta - theta_goal|` applies while distance > 0.5 m, weight 0.1. `r_position = (1/T_r) * 1/(1+||x - r_goal||^2)` applies over the last 2 s, weight 10.0. `r_stall = -1` if speed < 0.1 m/s and distance > 0.5 m. On stair terrain the robot spawns 0.3-1 m from the steps, facing them within +/-0.1 rad, with the goal at the top. Heading drift is not discussed explicitly. [arXiv 2402.06143](https://arxiv.org/abs/2402.06143)
- Agile But Safe (He et al. 2024). The agile policy observes the goal's relative position **and heading** in the base frame and gets no velocity command. Reward `30*r_heading` with `1/(1+||e/sigma||^2) * 1(t > T - T_r)/T_r`, sigma = 1 rad, T_r = 2 s, disabled when the goal is > 2 m away. Goal heading = `atan2(y_goal, x_goal) + U(-0.3, 0.3)`. [arXiv 2401.17583](https://arxiv.org/abs/2401.17583)

**Does heading feedback reduce drift? Direct evidence**
- Lateral drift from a learned left/right bias at zero yaw command has been quantified, on a Unitree G1 humanoid (not a quadruped). Closing the loop on lateral position and heading, `l = beta_y*||y_base - y_des||^2 + beta_psi*||psi_base - psi_des||^2` with beta = 25 inside an MPPI refinement on top of the RL policy, cut lateral-position RMSE from **0.339 m to 0.022 m** and lateral-velocity RMSE from 0.046 to 0.021 m/s. The paper names the cause as "a persistent left-right bias due to stochastic optimization, contact discontinuities". [RGB, arXiv 2606.25123](https://arxiv.org/abs/2606.25123)

### Inferences
- (Inference) legged_gym-style heading mode is a proportional heading loop. If the policy has a yaw-rate bias b (actual = commanded + b), the loop settles where `k * e_psi = -b`, so heading error `e_psi = b/k`. With k = 0.5, a 0.05 rad/s bias leaves a 0.1 rad heading offset. At vx = 1 m/s that alone gives about 0.1 m lateral drift per metre travelled. Heading mode therefore turns unbounded heading drift into bounded heading error, but **not** into bounded lateral error. On a 2 m-wide staircase you also need a cross-track term: (a) feed lateral offset into the heading target (Stanley / pure-pursuit style, `psi_target = psi_path + atan(k_y * e_y / v)`), or (b) add a vy correction, or (c) give the policy a waypoint/goal direction as in Chamorro et al. and Extreme Parkour. None of the RL frameworks above implements cross-track feedback. The MPPI result above is the closest sourced evidence that position + heading feedback removes most of the drift.
- (Inference) Since the frameworks compute the yaw command outside the policy, the same wrapper can run at deployment with any heading estimate (IMU yaw or odometry). Whether the competition evaluator lets the team close this loop on its side, or only sends raw vx/vy/yaw-rate, is a rules question. See Gaps.
- (Inference) Heading mode also teaches the policy to track a *time-varying* yaw command that decays as the error closes. A yaw command that stays constant for the whole resample window (pure yaw-rate mode) never shows it that. With 0.3-0.5 heading lanes this is part of normal mjlab training.
- (Observed in the local repo) DHAV-1W configs set `twist_cmd.rel_heading_envs = 0.5` and `heading_control_stiffness = 0.5` in `xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py`. `phase1_env_cfg.py` and `phase2_env_cfg.py` set `heading_command = False` and `rel_heading_envs = 0.0` in some phases. So the sprint-phase policies may have had little or no heading-loop training.

### Gaps
- I found no paper that A/B-tests heading mode against yaw-rate mode on straight-line drift for a quadruped. The drift reduction is shown only for MPPI-with-position-feedback on a humanoid.
- I did not check whether the competition evaluator lets the controller use world-frame heading or odometry.

---

## Q2. Which reward terms (exact formulas/weights) and observations support heading holding, lateral stability and turning?

### Takeaway
The standard stack is: exp-kernel tracking of vx/vy (w = 1.0) and yaw rate (w = 0.5), a lin_vel_z penalty (-2.0), an ang_vel_xy penalty (-0.05), and an orientation penalty on projected gravity (0 by default, often turned on). None of the base frameworks has a separate lateral-drift or heading reward. Lateral velocity sits inside the xy tracking kernel. Heading appears only in goal-reaching formulations (ABS, Chamorro, Extreme Parkour). High-speed work raises the orientation / roll-rate weights a lot: BP2 uses orientation -100 and roll/pitch rate -0.5 in stage 2.

### Cited Findings
**Formulas (legged_gym)**: [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
- `tracking_lin_vel = exp(-sum((cmd[:, :2] - base_lin_vel[:, :2])^2) / tracking_sigma)`
- `tracking_ang_vel = exp(-(cmd[:, 2] - base_ang_vel[:, 2])^2 / tracking_sigma)`
- `lin_vel_z = base_lin_vel_z^2`
- `ang_vel_xy = sum(base_ang_vel[:, :2]^2)`
- `orientation = sum(projected_gravity[:, :2]^2)`
- `stand_still = sum|q - q0| * (||cmd_xy|| < 0.1)`

**Weights (legged_gym defaults)**: `tracking_lin_vel = 1.0`, `tracking_ang_vel = 0.5`, `lin_vel_z = -2.0`, `ang_vel_xy = -0.05`, `orientation = -0.`, `torques = -1e-5`, `dof_acc = -2.5e-7`, `feet_air_time = 1.0`, `collision = -1.`, `action_rate = -0.01`. Also `tracking_sigma = 0.25` and `only_positive_rewards = True`. [legged_robot_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py)

**Isaac Lab (v2.1.0)**: `track_lin_vel_xy_exp` w = 1.0, std = sqrt(0.25). `track_ang_vel_z_exp` w = 0.5, std = sqrt(0.25), both `exp(-err/std^2)`. `lin_vel_z_l2` -2.0, `ang_vel_xy_l2` -0.05, `dof_torques_l2` -1e-5, `dof_acc_l2` -2.5e-7, `action_rate_l2` -0.01, `feet_air_time` 0.125, `undesired_contacts` -1.0, `flat_orientation_l2` 0.0 (= `sum(projected_gravity_b[:, :2]^2)`). [velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py), [envs/mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab/isaaclab/envs/mdp/rewards.py)
- Isaac Lab also ships `track_lin_vel_xy_yaw_frame_exp`, which tracks velocity in the yaw-only frame via `quat_rotate_inverse(yaw_quat(root_quat_w), root_lin_vel_w)` so that roll/pitch don't leak into the tracked vx/vy. It also ships `track_ang_vel_z_world_exp`, which tracks the world-z yaw rate. [locomotion mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/rewards.py)

**mjlab velocity defaults**: `track_linear_velocity` w = 2.0, std = sqrt(0.25). `track_angular_velocity` w = 2.0, std = sqrt(0.5). `upright` w = 1.0, std = sqrt(0.2). `body_ang_vel` and `angular_momentum` penalties are set to 0.0 ("override per-robot"). Also `action_rate_l2` -0.1, `dof_pos_limits` -1.0, `feet_slip` -0.1, `feet_clearance` -2.0, `feet_swing_height` -0.25, `soft_landing` -1e-5. [mjlab velocity_env_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/velocity_env_cfg.py)

**Rapid Locomotion (Margolis et al. 2022, Mini Cheetah), Table VI**: lin-vel tracking `exp{-|v_xy - v_xy^cmd|^2/sigma}` +0.02; yaw tracking `exp{-(w_z - w_z^cmd)^2/sigma}` +0.01; vz^2 -0.04; |w_xy|^2 -0.001; base height (h - h0)^2 -0.6; orientation |g_xy|^2 -0.002; self-collision -0.02; joint limit -0.2; torques -2e-7; joint acc -5e-9; action rate -2e-4; foot airtime +0.02. [arXiv 2205.02824](https://arxiv.org/abs/2205.02824)
- (Inference) These are exactly the legged_gym defaults multiplied by dt = 0.02 (1.0 -> 0.02, 0.5 -> 0.01, -2 -> -0.04, -0.05 -> -0.001), consistent with legged_gym scaling reward scales by dt. The tracking:yaw ratio is the same 2:1.

**Walk These Ways (Margolis & Agrawal 2022) train script overrides**: `orientation = 0.0`, `orientation_control = -5.0`, `lin_vel_z = -0.02`, `ang_vel_xy = -0.001`, `tracking_contacts_shaped_force = 4.0`, `tracking_contacts_shaped_vel = 4.0`. The base config has `tracking_lin_vel = 1.0`, `tracking_ang_vel = 0.5`, separate `tracking_sigma_lat/long/yaw = 0.25`, and inactive `tracking_lin_vel_lat` / `tracking_lin_vel_long` terms (0.). [WTW train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py), [WTW config](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot_config.py)

**Extreme Parkour**: `tracking_goal_vel = 1.5`, `tracking_yaw = 0.5` with `rew = exp(-|target_yaw - yaw|)`, `lin_vel_z = -1.0`, `ang_vel_xy = -0.05`, `orientation = -1.`. [extreme-parkour config](https://github.com/chengxuxin/extreme-parkour/blob/main/legged_gym/legged_gym/envs/base/legged_robot_config.py), [legged_robot.py](https://github.com/chengxuxin/extreme-parkour/blob/main/legged_gym/legged_gym/envs/base/legged_robot.py)

**BP2 high-speed quadruped (13.2 m/s treadmill, 11.65 m/s outdoors), two-stage rewards** [arXiv 2609.13289](https://arxiv.org/abs/2609.13289):
- Lin-vel tracking (xy combined, no separate lateral term) 1.0; yaw tracking 0.5; vz -2.0.
- **Roll/pitch angular velocity -0.02 (stage 1) -> -0.5 (stage 2)**.
- **Orientation |g_xy| -5 -> -100**.
- **Yaw rate squared: off -> -0.5** (stage 2).
- **Abduction mirror term: off -> -0.5** (stage 2).
- Base height -10 -> -20.
- Command ranges [-2, 12] m/s linear, [-1, 1] rad/s angular. No heading command.
- Indoor lateral tethers "limited excessive yaw and lateral drift during acceleration", which suggests that even this policy drifts at extreme speed.

**ABS regularisation**: orientation penalty `-20*(g_x^2 + g_y^2)`, plus roll/pitch-rate, vz, torque and flight penalties (flight -20). [arXiv 2401.17583](https://arxiv.org/abs/2401.17583)

**Observation design**
- Lee et al. 2024 (wheeled-legged ANYmal). The low-level obs is height samples around the wheels, IMU linear acceleration + angular velocity, joint states, and the 3-D command (vx, vy, yaw rate). It has **no heading input**. Heading and goal direction enter only through the high-level navigation policy, which sees two waypoints and outputs vx in [-1, 2], vy in [-0.75, 0.75], wz in [-1.25, 1.25]. [arXiv 2405.01792](https://arxiv.org/abs/2405.01792)
- legged_gym, Isaac Lab and mjlab: obs has the twist command only (Q1).
- ABS, Chamorro and Extreme Parkour put heading error or goal heading directly in the obs (Q1).

### Inferences
- (Inference) For DHAV-1W the cheapest additions are:
  1. A lateral-velocity term separated from vx in the tracking kernel (WTW's `tracking_lin_vel_lat` slot), so that a 0.1 m/s vy error at vx = 5 m/s is not swamped by the vx error.
  2. A yaw-frame tracking kernel (`track_lin_vel_xy_yaw_frame_exp`), so roll and pitch during bounding don't corrupt the tracked velocity.
  3. A heavier projected-gravity / roll-rate penalty in a later fine-tune stage, following the BP2 stage-2 pattern.
  The specific weights for DHAV-1W are not sourced and would need tuning.
- (Inference) BP2's stage-2 "yaw rate squared -0.5" and "abduction mirror -0.5" target exactly the yaw/lateral asymmetry seen at high speed, but they suppress turning. Use them only in a straight-sprint lane, not in a turning lane.

### Gaps
- I could not get the low-level reward weights for Lee et al. 2024 (they are in the Supplementary Materials, which were not in the fetched text).
- The sigma values for Rapid Locomotion were not in the extracted text.

---

## Q3. Which high-speed papers show turning while running, and how do their command samplers cover combined vx + yaw rate?

### Takeaway
Turning at speed is limited by friction (centripetal force), so the feasible (vx, wz) set has an inverse boundary, wz ~ 1/vx. Rapid Locomotion's grid adaptive curriculum exists because independent box sampling of vx and wz generates infeasible high-speed / high-yaw pairs. Most fast policies either sample vx and wz independently over modest yaw ranges (Lee 2024: +/-1.5 rad/s up to +/-2.5 m/s; BP2: +/-1 rad/s up to 12 m/s) or switch to goal-reaching (ABS) and let the policy find feasible turns. No source I found reports a yaw rate held *at top speed*.

### Cited Findings
**Rapid Locomotion (Margolis, Yang, Paigwar, Chen, Agrawal, RSS 2022, Mini Cheetah)**: [arXiv 2205.02824](https://arxiv.org/abs/2205.02824)
- Speed and spin results:
  - Sustained up to 3.9 m/s (Froude 5.1).
  - Indoor command ramp to 6.0 m/s gave 3.81 m/s average across seeds; 5.46 m/s in sim with sysID.
  - 3.4 m/s average over a 10 m dash on grass.
  - Spinning in place reached **5.7 rad/s** (about 90% of the 6.28 rad/s model-based record).
  - One policy does both running and spinning, but no yaw rate *at top speed* is reported.
- **Grid adaptive curriculum** over the joint (vx, wz) space:
  - Initialised uniform on vx in [-1, 1], wz in [-1, 1].
  - Grid resolution 0.5 m/s x 0.5 rad/s.
  - When an episode's command is at the frontier and the reward exceeds threshold gamma, density is added to the **4-connected neighbour cells**.
  - The value of gamma is not stated in the extracted text.
  - The paper notes Eq. 11 appears to invert the prose condition.
- Coupling: the command-area boundary is inverse-shaped. The authors attribute it to centrifugal force that friction must counter, giving **wz ~ 1/vx** when active. "Box" curricula sample vx and wz independently and often generate infeasible high-speed turning combos. The grid curriculum models the joint distribution to avoid this.

**Walk These Ways code (same grid idea, as shipped)**: [WTW train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py), [WTW curriculum.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/curriculum.py), [WTW config](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot_config.py)
- Grid and ranges:
  - `num_bins_vel_x = 21`, `num_bins_vel_y = 1`, `num_bins_vel_yaw = 21` over `limit_vel_x = [-5.0, 5.0]`, `limit_vel_y = [-0.6, 0.6]`, `limit_vel_yaw = [-5.0, 5.0]`.
  - Initial `lin_vel_x = [-1.0, 1.0]`, `ang_vel_yaw = [-1.0, 1.0]`.
  - `resampling_time = 10`, `distributional_commands = True`.
- Thresholds: `curriculum_thresholds.tracking_lin_vel = 0.8`, `tracking_ang_vel = 0.7`; the gait-tracking thresholds are 0.90.
- Update: `RewardThresholdCurriculum.update(bin_inds, task_rewards, success_thresholds, local_range=0.5)`. A bin succeeds only if *all* task rewards exceed their thresholds (product of indicators). Successful bins get `weights += 0.2` (clipped to [0, 1]), and so do neighbours within `local_range`.

**mjlab staged command curriculum (time-based, couples vx and yaw)**: the `commands_vel` stages are `{step 0: lin_vel_x (-1.0, 1.0), ang_vel_z (-0.5, 0.5)}`, `{step 5000*24: lin_vel_x (-1.5, 2.0), ang_vel_z (-0.7, 0.7)}`, `{step 10000*24: lin_vel_x (-2.0, 3.0)}`. The ranges widen by step count, not by performance, and vx and wz are still sampled independently. [mjlab velocity_env_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/velocity_env_cfg.py), [mjlab curriculums.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/mdp/curriculums.py)

**Lee et al. 2024, Science Robotics, wheeled-legged ANYmal navigation + locomotion**: [arXiv 2405.01792](https://arxiv.org/abs/2405.01792)
- Low-level commands sampled uniformly: vx in [-2.5, 2.5] m/s, vy in [-1.2, 1.2] m/s, wz in [-1.5, 1.5] rad/s. A new command is drawn each episode, with a 0.005 per-step probability of resampling.
- Speeds: peak **5.0 m/s** on flat ground; hardware limit 6.3 m/s (the Discussion says 6.2 m/s); average mission speed 1.68 m/s, mechanical COT 0.16.
- No cornering or turning-rate results are reported. Turning is handled by the high-level policy's waypoint-driven commands.

**Agile But Safe (He et al., RSS 2024, Go1)**: goal-reaching instead of velocity tracking. Peak 3.1 m/s real, 4.0 m/s sim. Fig. 12 shows **> 6 rad/s yaw during a rapid right turn**. Goals are sampled x ~ U(1.5, 7.5) m, y ~ U(-2, 2) m, so the turns come out of the goal geometry. The agile reward pays forward speed normalised by v_max = 4.5 m/s when the heading is within 105 deg of the robot-goal line. [arXiv 2401.17583](https://arxiv.org/abs/2401.17583)

**CHRL (Sci. Reports 2024)**: up to 3.45 m/s outdoor running and a **3.2 rad/s** maximum yaw rate on grass, reported as separate capabilities (search snippet only). [Nature Sci Rep](https://www.nature.com/articles/s41598-024-79292-4)

**BP2 (2026)**: 11.65-13.2 m/s with angular commands only in [-1, 1] rad/s. Adaptive command scheduling restricts only the linear command, `v_cmd,t+1 in [v_curr - 1, v_curr + 1]`. No yaw coupling, and no turning results at speed. [arXiv 2609.13289](https://arxiv.org/abs/2609.13289)

**Wheeled-legged turning context**:
- X2-N, a wheel-legged humanoid, uses a dedicated centrifugal-compensation reward for "high-speed turning" (details in Q5). [arXiv 2604.21541](https://arxiv.org/abs/2604.21541)
- FLORES compares turning cost of transport with the Unitree B2W: 0.24 vs 0.646 at 0.5 m radius, 0.139 vs 0.4 at 2.0 m (search snippet only). [arXiv 2507.22345](https://arxiv.org/abs/2507.22345)
- Go2-W long-distance RL: driving on wheels loads the hip joints and they overheat (search snippet only). [arXiv 2606.21387](https://arxiv.org/abs/2606.21387)

### Inferences
- (Inference) DHAV-1W's failure (3), never trained to turn above ~3 m/s, follows directly from mjlab's staged curriculum style and the yaw clip. Heading lanes are clipped to `ang_vel_z`, so if the sprint stages keep |wz| <= 0.5-0.7 the policy never sees large v*w products.
- (Inference) A Rapid-Locomotion / WTW style grid over (vx, wz) is the sourced way to cover high-speed turning. A 0.5 m/s x 0.5 rad/s grid over vx in [0, 6] and wz in [-2.5, 2.5] gives 13 x 11 bins. With per-bin success gating on both tracking terms (WTW: 0.8 lin, 0.7 yaw), the policy would grow toward the friction boundary on its own instead of being fed infeasible pairs.
- (Inference) An alternative that is cheaper to implement is to sample wz from a speed-dependent cap `|wz| <= min(wz_max, a_lat_max / max(|vx|, v_eps))`, with a_lat_max from Q4. This hard-codes the boundary Rapid Locomotion found. It is not sourced as a published method.
- (Inference) For the corridor-turn failure at 2-3 m/s, the ABS-style approach (a goal or waypoint behind the corner, with heading error in the obs) trains corner-taking directly instead of relying on a human-specified yaw rate.

### Gaps
- I did not fetch and verify primary sources for Barkour, ANYmal parkour (Hoeller et al. 2024), Swiss-Mile, or Unitree B2W/Go2-W RL turning at speed. No search result gave turning-at-speed numbers for them.
- I found no paper reporting a measured yaw rate *at* > 4 m/s for a legged or wheeled-legged RL policy.

---

## Q4. What causes drift in symmetric (mirror-augmented) policies, and what fixes are reported?

### Takeaway
Mirror augmentation and mirror loss push the policy toward symmetry but do not guarantee it. A residual left/right bias, from stochastic optimisation, contact discontinuities, or mis-mirrored observations, integrates into heading and lateral drift. The reported fixes are:
- equivariant-by-construction networks;
- checking that every observation is mirrored correctly;
- explicit lateral and heading feedback, either as a cost or a closed loop;
- stage-2 penalties on yaw rate and abduction asymmetry for straight sprinting.

### Cited Findings
- RGB (G1 humanoid, Isaac Lab PPO): "a pure RL baseline may fail to straight walk under a zero angular velocity command". The bias is attributed to "stochastic optimization, contact discontinuities". A position + heading straight-walk cost (beta = 25) cut lateral RMSE from 0.339 to 0.022 m. The paper says symmetric locomotion is hard to learn "even when trained with symmetric observations and rewards". It does not state whether mirror augmentation was used. [arXiv 2606.25123](https://arxiv.org/abs/2606.25123)
- Su et al., "Leveraging Symmetry in RL-based Legged Locomotion Control" (PPOaug vs PPOeqic): augmentation fills the buffer with mirrored transitions, but the network can still represent asymmetric functions. Equivariant MLPs (hard symmetry) outperform augmentation (search snippet only). [paper PDF](https://equirob2024.github.io/papers/SymRob-2024_paper_7.pdf)
- rsl_rl issue #237: rsl_rl's `RslRlSymmetryCfg` supports data augmentation and a mirror loss. Neither structurally guarantees an equivariant policy. The issue proposes a model with `pi(Ms) = M pi(s)` and `V(Ms) = V(s)` by construction (search snippet only). [GitHub issue](https://github.com/leggedrobotics/rsl_rl/issues/237)
- Abdolhosseini et al. 2019 compare symmetry loss, augmentation, symmetric architecture and phase mirroring. They note that augmented samples are not strictly on-policy (search snippet only). [UBC PDF](https://www.cs.ubc.ca/~van/papers/2019-MIG-symmetry/2019-MIG-symmetry.pdf)
- Yu et al. 2018 introduced the mirror-symmetry loss in the policy objective, not in the reward. [arXiv 1801.08093](https://arxiv.org/abs/1801.08093)
- Gear-driven humanoid with foot IMUs: hardware asymmetry produced undesired yaw velocities. Symmetric data augmentation was used to remove them. Local-frame sensors, such as foot IMUs, need explicit frame transforms when mirrored, or the symmetry is wrong (search snippet only). [arXiv 2504.00614](https://arxiv.org/abs/2504.00614)
- BP2 adds an "abduction mirror" penalty (-0.5) and a yaw-rate-squared penalty (-0.5) in stage 2 of high-speed training. Even so, it used lateral tethers indoors that "limited excessive yaw and lateral drift during acceleration". [arXiv 2609.13289](https://arxiv.org/abs/2609.13289)

### Inferences
- (Inference) The DHAV-1W stair drift (1.08 m over ~18 steps, ~6 cm per step) fits a small per-impact yaw/lateral bias that accumulates with no heading feedback (yaw-rate-only commands). Each stair contact during a bounding gait with flight is a discontinuous impulse. Any asymmetry in contact timing turns into a yaw kick, and nothing in the command loop corrects it.
- (Inference) Candidate asymmetry sources to audit:
  1. The mirror map for wheel joints. Wheel spin direction and sign conventions under left/right reflection are easy to get wrong.
  2. Hip abduction signs.
  3. Any obs in a non-mirrored frame.
  4. Asymmetric MJCF geometry or contact ordering between MuJoCo Warp and CPU MuJoCo.
  This list is unsourced and specific to this robot.
- (Inference, unsourced) Exploration std pinned at the 0.5 cap on hips and wheels means training rollouts carry large lateral and wheel-speed noise, while evaluation runs the deterministic mean. The policy may rely on noise-averaged behaviour that the mean action doesn't reproduce. Annealing the std cap, or a final low-noise fine-tune, is a plausible fix, but I found no source that measures its effect on drift.

### Gaps
- I found no source that ties PPO action-std caps or entropy schedules to heading drift.
- I found no quantitative quadruped (as opposed to humanoid) measurement of mirror-augmented policy drift.

---

## Q5. Cornering physics for fast wheeled/legged robots: lean, centripetal limits, wider stance. Any quantitative limits?

### Takeaway
Two limits bound sustained turning at forward speed v.
- Friction: `v * wz <= mu * g`. Rapid Locomotion's empirical wz ~ 1/vx boundary is this limit.
- Rollover / tip-over: `v * wz <= g * (T/2) / H`, the static stability factor with track width T and CoM height H.
Leaning into the turn by `theta = atan(v * wz / g)` moves the resultant force back inside the support polygon. X2-N rewards this explicitly. A wider stance (larger T) or a lower CoM raises the tip-over limit proportionally.

### Cited Findings
- Rapid Locomotion: the command-area boundary is inverse-shaped (wz ~ 1/vx), attributed to centrifugal force that friction must counter. [arXiv 2205.02824](https://arxiv.org/abs/2205.02824)
- X2-N (wheel-legged humanoid, 2026): "Centrifugal effects substantially impacts locomotion stability ... with elevated CoM during high-speed turning."
  - Lean target: `theta_des = arctan(v_x * w_yaw / g)`.
  - Reward: `R_cen = -(a_y^obs - min(0.3, sin(theta_des)))^2`. "The constant 0.3 limits excessive body inclination for safety" (sin^-1 0.3 = 17.5 deg).
  - The weight is not reported in the extracted text. The ablation says the term "improves turning agility and stability".
  - Caveat: the extract describes `a_y^obs` as IMU-measured lateral acceleration, but comparing it with sin(theta) only makes sense if it is gravity-normalised or the projected-gravity y component. Check the PDF.
  [arXiv 2604.21541](https://arxiv.org/abs/2604.21541)
- Static stability factor: `SSF = T / (2H)`. Rollover occurs when sustained lateral acceleration (in g) exceeds SSF. The real-world threshold is often lower than SSF predicts, because of dynamics and compliance (search snippet only). [TRB Special Report 265](https://onlinepubs.trb.org/onlinepubs/sr/sr265.pdf), [NHTSA NCAP SSF measurements](https://downloads.regulations.gov/NHTSA-2001-9663-0497/attachment_1.pdf)
- Measured robot yaw capabilities, not at top speed:
  - Mini Cheetah spin: 5.7 rad/s. [arXiv 2205.02824](https://arxiv.org/abs/2205.02824)
  - Go1 rapid turn: > 6 rad/s. [arXiv 2401.17583](https://arxiv.org/abs/2401.17583)
  - CHRL: 3.2 rad/s outdoors (search snippet only). [Sci Rep](https://www.nature.com/articles/s41598-024-79292-4)

### Inferences (physics; numbers are illustrative, not sourced)
- Friction limit, `wz_max = mu * g / v`, with g = 9.81:

  | v (m/s) | mu = 0.6 | mu = 0.8 | mu = 1.0 |
  |---|---|---|---|
  | 2 | 2.94 rad/s | 3.92 rad/s | 4.91 rad/s |
  | 3 | 1.96 rad/s | 2.62 rad/s | 3.27 rad/s |
  | 5.1 | 1.15 rad/s | 1.54 rad/s | 1.92 rad/s |

  These are upper bounds. Bounding with flight phases cuts the time-averaged available friction roughly by the stance duty factor, and skidding wheels use up part of the friction cone (see the project's own finding that skidding wheels brake above 3.44 m/s).
- Tip-over limit: `a_lat_max = g * (T/2) / H`. For example, a half-track of 0.15 m and a CoM height of 0.30 m give a_lat_max = 4.9 m/s^2, so wz_max = 0.96 rad/s at 5.1 m/s and 1.6 rad/s at 3 m/s. These dimensions are placeholders; substitute DHAV-1W's actual hip/wheel track and CoM height. Widening the stance by 2 x 3 cm (0.15 -> 0.18 m half-track) raises the limit by 20%.
- Lean needed for a coordinated turn: at 3 m/s and 1 rad/s, theta = atan(3/9.81) = 17 deg. At 5 m/s and 1 rad/s, theta = 27 deg. X2-N's 0.3 cap (17.5 deg) would saturate around v*w = 3.1 m/s^2.
- (Inference) For the corridor turn at 2-3 m/s: if the course needs a 90 deg turn within about 1 m of travel, the yaw rate needed is about pi/2 / (1/2.5) = 3.9 rad/s at 2.5 m/s, i.e. a_lat about 9.8 m/s^2. That is at or above the friction limit for mu <= 1, so the policy must slow down before the corner (ABS-style goal reaching learns this) or take a wider arc.
- (Inference) A wheeled quadruped with fixed-axis wheels yaws partly by lateral wheel skid, unless hip abduction or leg placement steers the contact patch. Lateral skid shares the friction cone with the centripetal force. This is one more reason the usable a_lat for DHAV-1W may sit well below mu*g.

### Gaps
- I found no paper that gives a quantitative max-yaw-at-speed envelope for a wheeled-legged quadruped, or that measures how stance width changes in learned policies during fast turns.
- Cheetah/animal turning lean data, MIT Cheetah 3 or ANYmal turning-at-speed MPC numbers, and B2W turning specs were not retrieved.
