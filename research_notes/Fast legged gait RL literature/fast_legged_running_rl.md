# Fast legged running via RL: speeds, gaits, reward tables, training recipes

Scope: RL controllers that make quadrupeds (and Cassie where directly relevant) run fast. Every weight below is quoted from the paper text or from the public training code (cloned on 2026-11-06). Where paper and code disagree, both are given and flagged. "Inferred" marks values I derived; "gap" marks what could not be found.

Conventions used throughout:
- Isaac-Gym-lineage code (legged_gym, rapid-locomotion-rl, walk-these-ways) multiplies every configured reward scale by the policy timestep `dt` at startup (`self.reward_scales[key] *= self.dt`), so a config scale of 1.0 at 50 Hz is a per-step weight of 0.02. The papers' tables list the per-step (post-`dt`) numbers; the configs list the pre-`dt` numbers. Both are given below.
- Froude number Fr = v² / (g · l_leg). For the target robot (22.9 kg, l ≈ 0.3 m) the speed at a given Fr is v = sqrt(Fr · 9.81 · 0.3) = 1.716 · sqrt(Fr) m/s. Mass does not enter Fr; what does change with mass is torque density, so Fr equivalence is a kinematic ceiling, not a guarantee.

---

## Q1. Margolis et al. 2022, "Rapid Locomotion via Reinforcement Learning" (MIT Mini Cheetah, 3.9 m/s)

### Takeaway
A plain legged_gym-style reward (velocity tracking + air-time bonus + base-height/orientation/smoothness penalties, total clipped at zero) with a grid-adaptive velocity curriculum and privileged-latent system ID reached 5.46 m/s in sim and 3.9 m/s sustained on the 9 kg Mini Cheetah (Fr 5.1); the paper never names the gait, and attributes the ceiling to hardware (mass, motor strength, leg length) and sim-to-real actuator/friction mismatch.

### Cited Findings

Robot, speeds, gait
- Mini Cheetah: mass 9 kg, standing height 30 cm, leg length 30 cm (Table III), "12 quasi-direct-drive actuators capable of maximum output torque of 17 N m". — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824)
- Sim top speed at a 6.0 m/s command: 5.46 m/s with system ID, 5.07 m/s without. Real (mocap): 3.81 ± 0.09 m/s average, "highest sustained speed of 3.9 m/s"; without system ID 2.49 ± 0.07 m/s. Outdoor 10 m dash on grass 2.94 s (≈3.4 m/s). Yaw rate on hardware 5.7 rad/s. "Our controller achieves a Froude number of 5.1". — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824)
- Gait at top speed: the paper text contains no occurrence of gallop/trot/bound/stride/duty/footfall for its own controller; the only flight-related phrase is "body control during flight phases". Gait type, stride frequency and flight fraction are not reported. — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824)
- "We found that the robot tends to sink its body at high speeds and lean into its heading." "This motivated us to introduce penalties on the robot's body height and orientation." — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824)

Reward table (paper Table VI, per-step weights)
- xy velocity tracking: exp(−‖v_xy − v_xy^cmd‖²/σ), +0.02
- yaw velocity tracking: exp(−(ω_z − ω_z^cmd)²/σ), +0.01
- z velocity: v_z², −0.04
- roll-pitch velocity: ‖ω_xy‖², −0.001
- base height: (h − h₀)², −0.6
- base orientation: ‖g_xy‖², −0.002 (as extracted; see code discrepancy below)
- self-collision indicator −0.02; joint-limit violation −0.2; joint torques ‖τ‖² −2e-7; joint accelerations ‖q̈‖² −5e-9; action rate ‖a_{t−1} − a_t‖² −2e-4
- foot airtime: Σ t_air · 1(new contact), +0.02
- σ values not stated in the paper. — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824)

Reward table (code, pre-`dt` scales; dt = 0.005 × 4 = 0.02 s)
- Base `Cfg.rewards.scales`: tracking_lin_vel 1.0, tracking_ang_vel 0.5, lin_vel_z −2.0, ang_vel_xy −0.05, torques −0.00001, dof_acc −2.5e-7, feet_air_time 1.0, collision −1.0, action_rate −0.01, orientation/base_height/dof_vel/stand_still 0; `only_positive_rewards = True` ("negative total rewards are clipped at zero"); `tracking_sigma = 0.25` for lin, lat, long and yaw. — [rapid-locomotion-rl mini_gym/envs/base/legged_robot_config.py](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym/envs/base/legged_robot_config.py)
- Mini Cheetah overrides: `torques = -0.0002`, `dof_pos_limits = -10.0`, `orientation = -5.`, `base_height = -30.`, `base_height_target = 0.30`, `soft_dof_pos_limit = 0.9`. So per-step: base height −0.6 (matches paper), orientation −0.1 (paper table says −0.002: discrepancy, code is authoritative for the released run), torques −4e-6, joint-limit −0.2, air time +0.02, tracking +0.02/+0.01, z-vel −0.04, ang_vel_xy −0.001, collision −0.02, action rate −2e-4, dof_acc −5e-9. — [mini_cheetah_config.py](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym/envs/mini_cheetah/mini_cheetah_config.py)
- Air-time reward code (verbatim): `first_contact = (self.feet_air_time > 0.) * contact_filt; self.feet_air_time += self.dt; rew_airTime = torch.sum((self.feet_air_time - 0.5) * first_contact, dim=1); rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1`. I.e. paid once at touchdown, equal to (swing time − 0.5 s), zero at zero command. — [legged_robot.py](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym/envs/base/legged_robot.py)
- Base-height reward code: `torch.square(base_height - self.cfg.rewards.base_height_target)` with target 0.30 m. Termination on contact of "base" or "thigh". — [legged_robot.py](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym/envs/base/legged_robot.py); [mini_cheetah_config.py](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym/envs/mini_cheetah/mini_cheetah_config.py)

Observation / action / control
- Per-step observation 42-d: joint angles (12), joint velocities (12), gravity direction in body frame (3), previous action (12), velocity command (3). Student adaptation module takes a 15-step history (42×15); teacher encodes 12 privileged domain parameters into an 8-d latent. Action: 12 joint position targets; PD Kp = 20, Kd = 0.5 "not tuned"; policy 50 Hz on Jetson TX2 NX. — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824)
- Code: `num_observations = 42`, `observe_vel = False`, `num_observation_history = 15`, `action_scale = 0.25`, `hip_scale_reduction = 0.5`, `decimation = 4`, sim `dt = 0.005`; default joint angles hip ±0.1, thigh −0.8, calf 1.62 rad; privileged obs: friction, restitution, base mass, COM displacement, motor strength (Kp/Kd factors flagged but not randomized). — [mini_cheetah_config.py](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym/envs/mini_cheetah/mini_cheetah_config.py)

PPO and budget
- Paper Table V: γ 0.99, GAE λ 0.95, 21 timesteps per rollout, 5 epochs, 4 minibatches, entropy 0.01, value coef 1.0, clip 0.2, reward normalization, lr 1e-3, 4096 envs, 400M total timesteps, Adam; "under three hours on a single NVIDIA RTX 3090"; text says 4000 envs; "about 92 real-time days" of experience. — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824)
- Code `PPO_Args`: value_loss_coef 1.0, clip 0.2, entropy 0.01, 5 epochs, 4 minibatches, lr 1e-3 with `schedule = 'adaptive'`, `desired_kl = 0.01`, γ 0.99, λ 0.95, max_grad_norm 1. `scripts/train.py`: `num_envs = 4000`, `runner.learn(num_learning_iterations=4000, init_at_random_ep_len=True)`. — [ppo.py](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym_learn/ppo/ppo.py); [train.py](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/scripts/train.py)

Grid adaptive curriculum
- Paper: initial uniform over v_x ∈ [−1, 1] m/s, ω_z ∈ [−1, 1] rad/s; grid resolution 0.5 m/s × 0.5 rad/s centred at (0,0); lateral v_y sampled separately from a small uniform range; after each episode, if the command's reward exceeds threshold γ ("a success threshold, γ, with constant value between 0 and 1", value not given) its 4-connected neighbours are added, "but only if the command is among the most challenging in the distribution". Ablation: no curriculum "fails to learn meaningful velocity control" (jitters in place); box-adaptive (independent marginals) "excludes the extremes"; grid-adaptive covers the largest command area. — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824)
- Code (`RewardThresholdCurriculum`): grid `x_vel = linspace(limit_vel_x[0], limit_vel_x[1], 51)` over [−10, 10] m/s (bin 0.4 m/s), `y_vel` 2 bins over [−0.6, 0.6], `yaw_vel` 51 bins over [−10, 10] rad/s; initial `set_to(low, high)` = 1.0 inside lin_vel_x [−0.6, 0.6], lin_vel_y [−0.6, 0.6], yaw [−1, 1] (Mini Cheetah config). Update at each 10 s command resample: `is_success = (lin_vel_rewards > lin_vel_threshold) * (ang_vel_rewards > ang_vel_threshold)` where thresholds are `0.8 × scale(tracking_lin_vel)` and `0.5 × scale(tracking_ang_vel)` on the per-step mean of the tracking terms; on success `weights[bin] += 0.2` (clipped to 1) and every bin within ±0.5 in all dimensions (`local_range=0.5`) gets `+= 0.2`. Sampling: bin ∝ weight, then uniform inside the cell. — [curriculum.py](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym/envs/base/curriculum.py); [legged_robot.py `_resample_commands`, `_init_command_distribution`](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym/envs/base/legged_robot.py)

Domain randomization (paper Table I / code)
- Ground friction 0.05–4.00 (code 0.05–4.5), restitution 0.00–1.00 (default terrain restitution 0.5), payload −1.0 to 3.0 kg, COM ±0.10 m, motor strength 90–110 %; code `rand_interval_s = 6`, `push_robots = False`, flat terrain, `terrain curriculum = False`. — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824); [mini_cheetah_config.py](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym/envs/mini_cheetah/mini_cheetah_config.py)

What limited top speed
- "The maximum attainable speed is intimately tied to the robot's hardware properties, such as its weight, motor strength, and leg length." Sim-to-real gap: the simulator may overestimate motor strength or friction. Centrifugal constraint couples v_x and ω_z (ω_z ∼ 1/v_x). No torque-speed-curve analysis. — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824)
- Concurrent work Ji et al. 2022 (KAIST, Mini Cheetah "1.8 kg heavier and 1 cm longer"): 3.54 m/s average across a μ = 0.22 plate with a concurrently trained state estimator. — [arXiv 2202.05481](https://arxiv.org/abs/2202.05481)

### Inferences
- 4000 envs × 24 steps × 4000 iterations = 384M ≈ the paper's 400M timesteps, so the released `train.py` reproduces the paper budget (≈3 h on one RTX 3090).
- The air-time term is (t_air − 0.5 s) at touchdown with per-step weight 0.02, so swings shorter than 0.5 s are penalised; at 3.9 m/s this is the only term that pushes toward long aerial phases, and it is weak relative to the −0.6·(h−0.30)² height term and the −0.04·v_z² term, which both oppose bounding-style vertical excursion. Whether the resulting high-speed gait had a true flight phase is unverified.
- The code's expansion rule (any bin within ±0.5 of a successful bin, in all three dims) is a Moore-style neighbourhood, broader than the paper's "4-connected neighbours" wording.
- Fr-equivalence for the target robot (l ≈ 0.3 m, same as Mini Cheetah): 3.9 m/s real ↔ Fr 5.1; 5.46 m/s sim ↔ Fr 10.1 (inferred). Torque density: Mini Cheetah 17 N·m / 9 kg = 1.9 N·m/kg; a 22.9 kg robot needs ≈43 N·m peak per joint for parity (inferred).

### Gaps
- Gait type / stride frequency / duty factor / flight fraction of the 3.9 m/s run are not in the paper text; the IJRR 2024 extended version could not be fetched (HTTP 403).
- Numerical curriculum threshold γ (code uses 0.8 / 0.5 of the max tracking reward) and tracking σ (code 0.25) are only in the code.

---

## Q2. Margolis & Agrawal 2022, "Walk These Ways" (Go1, gait-conditioned)

### Takeaway
WTW gives the policy four per-foot clock inputs plus explicit gait parameters and shapes contacts with two von-Mises-smoothed force/velocity terms; the positive task reward is multiplied by exp(negative aux reward / 0.02) in the released code (the paper writes exp(0.02 · r_aux), a 2500× discrepancy in effective sharpness). Velocity curriculum goes to ±3.0 m/s and gait frequency to 4 Hz, but no hardware top speed is reported.

### Cited Findings

Robot
- Unitree Go1 weight "12kg±1.5kg" with battery; joint motors 23.70 N·m (body/thigh) and 35.55 N·m (knee, 1.5 ratio). — [Go1 datasheet](https://www.generationrobots.com/media/unitree/Go1%20Datasheet_EN%20v3.0.pdf)

Reward structure (paper)
- r = r_task · exp(c_aux · r_aux), c_aux = 0.02; r_task = sum of positive terms, r_aux = sum of negative terms, "so the agent always gets positive reward for progress". — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238)
- Code (verbatim): `self.rew_buf[:] = self.rew_buf_pos[:] * torch.exp(self.rew_buf_neg[:] / self.cfg.rewards.sigma_rew_neg)` with `sigma_rew_neg = 0.02`, flag `only_positive_rewards_ji22_style = True`. — [walk-these-ways legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py); [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)

Reward table — paper per-step weight (code pre-`dt` scale, dt = 0.02)
- Task: xy velocity tracking exp(−‖v_xy − v_xy^cmd‖²/σ) 0.02 (code tracking_lin_vel 1.0, σ = 0.25); yaw tracking 0.01 (code 0.5, σ_yaw 0.25).
- Augmented aux: swing-phase force tracking Σ_foot [1 − C^cmd]·exp(−‖f‖²/σ_cf) −0.08 (code `tracking_contacts_shaped_force = 4.0`, `gait_force_sigma = 100`); stance-phase velocity tracking Σ_foot C^cmd·exp(−‖v_xy^foot‖²/σ_cv) −0.08 (code `tracking_contacts_shaped_vel = 4.0`, `gait_vel_sigma = 10`); body height (h_z − h_z^cmd)² −0.2 (code `jump = 10.0`); body pitch (φ − φ^cmd)² −0.1 (code `orientation_control = -5.0`); Raibert footswing (p^f_xy − p^{f,cmd}_xy(s_y^cmd))² −0.2 (code `raibert_heuristic = -10.0`); footswing height Σ (h^f_z − h^{f,cmd}_z)²·C^cmd −0.6 (code `feet_clearance_cmd_linear = -30.0`).
- Fixed aux: v_z² −4e-4 (code lin_vel_z −0.02); ‖ω_xy‖² −2e-5 (code ang_vel_xy −0.001); foot slip ‖v_xy^foot‖² −8e-4 (code feet_slip −0.04); thigh/calf collision −0.02 (code collision −5.0 → −0.1 per step: discrepancy); joint-limit violation −0.2 (code dof_pos_limits −10); torques −2e-5; joint velocities −2e-5 (code dof_vel −1e-4 → −2e-6: discrepancy); joint accelerations −5e-9 (code dof_acc −2.5e-7); action smoothing 1st and 2nd order −2e-3 each (code action_smoothness_1/2 −0.1). Unused in code: feet_air_time 0.0, feet_contact_forces 0.0, feet_impact_vel 0.0, base_height 0.0, orientation 0.0. — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238); [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)

Reward code (verbatim from `corl_rewards.py`)
- `_reward_tracking_contacts_shaped_force`: `reward += - (1 - desired_contact[:, i]) * (1 - torch.exp(-1 * foot_forces[:, i] ** 2 / self.env.cfg.rewards.gait_force_sigma))` summed over 4 feet, `return reward / 4`.
- `_reward_tracking_contacts_shaped_vel`: `reward += - (desired_contact[:, i] * (1 - torch.exp(-1 * foot_velocities[:, i] ** 2 / self.env.cfg.rewards.gait_vel_sigma)))`, `/ 4`.
- `_reward_jump`: `jump_height_target = self.env.commands[:, 3] + self.env.cfg.rewards.base_height_target; reward = - torch.square(body_height - jump_height_target)` (base_height_target 0.30 m).
- `_reward_feet_clearance_cmd_linear`: `phases = 1 - torch.abs(1.0 - torch.clip((self.env.foot_indices * 2.0) - 1.0, 0.0, 1.0) * 2.0); target_height = self.env.commands[:, 9].unsqueeze(1) * phases + 0.02; rew = torch.square(target_height - foot_height) * (1 - self.env.desired_contact_states)` (triangular swing-height profile peaking mid-swing at the commanded footswing height; 2 cm foot radius offset).
- `_reward_raibert_heuristic`: nominal feet at ±stance_width/2 (default 0.3 m) and ±stance_length/2 (default 0.45 m) in the yaw-aligned body frame; `phases = torch.abs(1.0 - (self.env.foot_indices * 2.0)) * 1.0 - 0.5; desired_xs_offset = phases * x_vel_des * (0.5 / frequencies); desired_ys_offset = phases * (yaw_vel_des * desired_stance_length / 2) * (0.5 / frequencies)` with rear-foot y offsets negated; reward = Σ (|desired − actual|)² over 4 feet × xy.
- `_reward_feet_slip`: Σ over feet with contact (or contact last step) of ‖v_xy^foot‖². `_reward_action_smoothness_2`: Σ (q^tgt_t − 2q^tgt_{t−1} + q^tgt_{t−2})². — [corl_rewards.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py)

Gait definition and clock
- Timing offsets θ = (θ1, θ2, θ3): pronk (0,0,0), trot (0.5,0,0), bound (0,0.5,0), pace (0,0,0.5), gallop (0.25,0,0); continuous interpolation supported. Phase t advances by f_cmd/f_π per step. Per-foot clocks t^FR = t+θ2+θ3, t^FL = t+θ1+θ3, t^RR = t+θ1, t^RL = t+θ2. Contact indicator C = Φ(t_foot,σ)(1 − Φ(t_foot − 0.5,σ)) + Φ(t_foot − 1,σ)(1 − Φ(t_foot − 1.5,σ)), Φ a normal CDF approximating the von Mises form of Siekmann et al. Policy clock inputs [sin(2πt^FR), sin(2πt^FL), sin(2πt^RR), sin(2πt^RL)]. — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238)
- Code: `self.gait_indices = torch.remainder(self.gait_indices + self.dt * frequencies, 1.0)`; `foot_indices = [gait + phases + offsets + bounds, gait + offsets, gait + bounds, gait + phases]` (commands[4..8] = frequency, phase, offset, bound, duration); the stance portion of each clock is warped to [0, 0.5] and the swing portion to [0.5, 1] using `durations`; `kappa = self.cfg.rewards.kappa_gait_probs` = 0.07 and `smoothing_cdf_start = Normal(0, kappa).cdf`; `clock_inputs[:, i] = sin(2π foot_indices[i])`. — [legged_robot.py `_step_contact_targets`](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py); [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)

Command ranges — paper Table 5 (code `train.py`)
- v_x: curriculum ±1.0 → ±3.0 m/s (code initial lin_vel_x [−1, 1], grid limit [−5, 5]); v_y ±0.6 m/s; ω_z ±1.0 → ±5.0 rad/s (code limit [−5, 5]); stepping frequency 1.5–4.0 Hz (code `gait_frequency_cmd_range = [2.0, 4.0]`); θ offsets 0–1 (code phase/offset/bound each [0, 1]); duration fixed at 0.5 (code `gait_duration_cmd_range = [0.5, 0.5]`); body height 0.10–0.45 m (code body_height_cmd [−0.25, 0.15] relative to 0.30); pitch ±0.4 rad; stance width 0.05–0.45 m (code [0.10, 0.45]); stance length (code [0.35, 0.45]); footswing height 0.03–0.25 m (code [0.03, 0.35]); resampling_time 10 s; num_commands 15. — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238); [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)

Curriculum
- Paper: gait sampled via a Gaussian centred on one of the symmetric gaits; velocity on a grid with 0.5 bins; advancement thresholds on episodic reward terms: velocity 0.8, yaw 0.7, swing 0.95, stance 0.95. Code: `num_bins_vel_x = 21`, `num_bins_vel_yaw = 21` over [−5, 5] (bin 0.5); `curriculum_thresholds`: tracking_lin_vel 0.8, tracking_ang_vel 0.7, tracking_contacts_shaped_vel 0.90, tracking_contacts_shaped_force 0.90; success requires all thresholds simultaneously (`is_success = is_success * (task_reward > success_threshold)`), expansion `local_range = 0.5`. — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238); [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py); [curriculum.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/curriculum.py)

Observations, actions, control, PPO, budget
- Inputs: 30-step history of (joint pos/vel, body-frame gravity, commands, behaviour parameters, previous actions, clocks); estimator predicts body velocity and friction; policy MLP [512, 256, 128] ELU, estimator [256, 128]; 12 joint position targets; PD kp 20, kd 0.5; 50 Hz; actuator network maps PD error to torque; ≈20 ms constant action delay modelled. — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238)
- Code: `num_observations = 70`, `num_observation_history = 30`, `num_privileged_obs = 2`, `observe_two_prev_actions`, `observe_gait_commands`, `observe_clock_inputs` all True; `control_type = "actuator_net"`, `action_scale = 0.25`, `decimation = 4`, sim dt 0.005; `lag_timesteps = 6` randomized. — [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py); [go1_config.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/go1/go1_config.py)
- PPO (paper): 4096 envs, 21 steps/rollout, 5 epochs, 4 minibatches, γ 0.99, λ 0.95, clip 0.2, entropy 0.01, lr 1e-3, Adam, reward normalization, 2.58 B timesteps. Code: `num_envs = 4000`, `num_steps_per_env = 24`, lr 1e-3 adaptive (desired KL 0.01), `max_iterations = 100000` in `train.py`. — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238); [ppo_cse/ppo.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym_learn/ppo_cse/ppo.py); [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)
- Domain randomization (paper Table 5 / code): payload −1.0 to 3.0 kg; motor strength 90–110 %; joint calibration offset ±0.02 rad; ground friction 0.40–1.00 (code `friction_range = [0.1, 3.0]`); restitution 0–1 (code [0, 0.4]); gravity offset ±1.0 m/s² (code interval 8 s); code `rand_interval_s = 4`, `push_robots = False`, flat ground only. Terminal: body height < 0.05 m or roll/pitch > 1.6 rad. — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238); [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)

Top speed and gait-free baseline
- Velocity curriculum reaches 3.0 m/s; the leap demo accelerates at a trot stepping from 2 to 4 Hz then pronks at 2 Hz. No hardware top speed stated. `play.py` tests "run forward at 3m/s for 5 seconds". — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238); [walk-these-ways README](https://github.com/Improbable-AI/walk-these-ways)
- "the gait-free policy will simply converge to one at random"; the gait-free baseline (same training minus augmented rewards) tracks slightly better on flat ground but "struggles at high combined linear and angular velocity"; trot and pace outperform it on platform terrain. — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238)

### Inferences
- Effective multiplier: with the code's sigma_rew_neg = 0.02 the total is r_pos · exp(50 · r_neg); a per-step aux sum of −0.1 (e.g. the two contact terms fully violated: 2 × −0.08) gives exp(−5) ≈ 0.007, i.e. contact shaping is practically a hard gate. With the paper's c_aux = 0.02 the same violation would cost only 0.2 %; the code form is what trained the released policies.
- Duration (stance fraction) is fixed at 0.5 in the released config, so a commanded flight phase can only come from the pronk offset (0,0,0) (all feet swing together); for trot/bound there is no clock-level flight at 50 % duty. Longer flight would require lowering `gait_duration_cmd_range` below 0.5.
- The Raibert term's step-length offset is phase · v_x · 0.5/f: at v_x = 3 m/s and f = 4 Hz the desired fore-aft foot excursion is ±0.19 m, roughly the Go1 leg length — this term is what links commanded speed to stride length in WTW.

### Gaps
- Hardware top speed and the gait used at the highest speed are not reported.
- σ_cf, σ_cv are only in code (100 N², 10 m²/s²); the paper table omits them.

---

## Q3. Siekmann et al. 2021, periodic reward composition (Cassie) and the Cassie 100 m dash

### Takeaway
Periodic reward composition is a sum of phase-gated penalties, c_swing,frc = −1 on foot force during swing and c_stance,spd = −1 on foot speed during stance, gated by von-Mises-smoothed indicators and summed with command/smoothness terms; the clock (sin of per-leg phase) and the swing ratio r are policy inputs because without them "the environment would become a non-stationary MDP". Running with flight is produced by raising the swing ratio; the follow-up 100 m work reached 4.10 m/s on hardware with an aerial phase from ≈2 m/s and hip-roll torque saturation as the limiter.

### Cited Findings

Formulation
- R(s,φ) = β + Σ_i R_i(s,φ), R_i = c_i · I_i(φ) · q_i(s); I_i(φ) ∈ {0,1} with start/end A_i, B_i von Mises distributed with means 2πa_i, 2πb_i and shared concentration κ (numeric κ not given); P(A_i < φ < B_i) = P(A_i < φ)(1 − P(B_i < φ)); policy trained on E[R] = Σ c_i E[I_i(φ)] q_i(s) + β. — [ar5iv 2011.01387](https://ar5iv.labs.arxiv.org/html/2011.01387)
- Coefficients: c_swing,frc = −1, c_swing,spd = 0, c_stance,spd = −1, c_stance,frc = 0. Swing occupies a fraction r of the cycle, stance 1 − r. Cycle φ ∈ [0,1]; per-leg offsets θ_left, θ_right. — [ar5iv 2011.01387](https://ar5iv.labs.arxiv.org/html/2011.01387)
- E[R_bipedal] = E[C_frc(φ+θ_left)] q_left,frc + E[C_frc(φ+θ_right)] q_right,frc + E[C_spd(φ+θ_left)] q_left,spd + E[C_spd(φ+θ_right)] q_right,spd; total E[R] = E[R_bipedal] + R_smooth + R_cmd + β. R_cmd penalises forward-speed error, lateral-speed error, orientation error; R_smooth penalises action difference, joint torque, pelvis acceleration. Weights for the single-gait policy not listed. — [ar5iv 2011.01387](https://ar5iv.labs.arxiv.org/html/2011.01387)
- Generic multi-gait policy (Table II): q_frc = 1 − exp(−ω‖foot_frc‖²/100), q_spd = 1 − exp(−2ω‖foot_spd‖²) (ω a standing-region gate); weights 0.4 bipedal, 0.3 command, 0.1 smoothness, 0.1 standing cost, 0.1 hop symmetry, plus constant 1. — [ar5iv 2011.01387](https://ar5iv.labs.arxiv.org/html/2011.01387)
- Gait families by offsets: hopping |θ_left − θ_right| ≈ 0; walking and running ≈ 0.5; galloping intermediate; skipping uses four phases per component with offset ≈ 0.5. "varying the phase ratios during training produces a walk-to-run transition"; hopping with more or less air time is learned the same way. No numeric r per gait. — [ar5iv 2011.01387](https://ar5iv.labs.arxiv.org/html/2011.01387)

Inputs, control, PPO
- Policy inputs: pelvis orientation and rotational velocity, joint positions/velocities, desired forward/lateral speed, phase ratios r, clock p = {sin(2π(φ+θ_left)/L), sin(2π(φ+θ_right)/L)} (sine only). "the policy must receive information about the periodic reward. Without it, the environment would become a non-stationary MDP." — [ar5iv 2011.01387](https://ar5iv.labs.arxiv.org/html/2011.01387)
- Action: 30-d = 10 joint position targets + 10 PD gain sets, added to neutral offsets/gains; policy 40 Hz, PD 2000 Hz. LSTM 2 × 128 (critic same); PPO with mirror loss; exploration std e⁻¹; batch 32 trajectories (≤300 steps), lr 1e-4, buffer 50 000, 4 epochs; stopped at 150 M samples, "24 to 36 hours per policy"; cassie-mujoco-sim. — [ar5iv 2011.01387](https://ar5iv.labs.arxiv.org/html/2011.01387)
- DR per rollout: joint damping 0.3–4.0×, joint mass 0.5–1.5×, friction 0.35–1.1, slope ±0.03 rad, encoder offset ±0.05 rad, policy rate randomized. — [ar5iv 2011.01387](https://ar5iv.labs.arxiv.org/html/2011.01387)

Cassie 100 m dash (Crowley et al., ICRA 2023; arXiv posted 2025)
- Same clock-conditioned recipe (LSTM, 40 Hz PD targets, 2 kHz PD, reward "a dense formulation from prior work (Dao, 2021)"); gait parameters searched: swing ratio 0.4–0.8 and stride frequency 1.25–1.875 (units as printed), training offsets ±0.2 ratio and ±0.625 frequency across 0–5 m/s commands. Hardware top speed 4.10 m/s average (sim command up to 5 m/s; "could not reach 5 m/s on hardware"); 100 m hardware times 26.11 s, 24.37 s, 27.38 s; sim ≈24.4 s at 4 m/s, ≈22 s at 5 m/s. "Cassie develops an aerial phase at about 2 m/s." Limit: "hip-roll motors reaching maximum torque" above ≈3 m/s, capping ground reaction force. Optimized trend: frequency falls and plateaus between ≈2 and 4 m/s then rises; ratio rises to near max and plateaus after ≈4 m/s. — [arXiv 2508.03070 HTML](https://arxiv.org/html/2508.03070)

### Inferences
- The periodic formulation has no explicit flight reward; flight follows from r > 0.5 with |θ_L − θ_R| = 0.5 (both legs' swing windows overlap), which is exactly the "swing ratio rises toward its max of 0.8" trend the 100 m paper reports at 4 m/s.
- The Cassie recipe gives the policy both the clock and the gait parameters; neither paper lets the gait emerge from rewards.

### Gaps
- Siekmann 2021 reports no m/s speeds for any gait, and no numeric κ, r, or term weights for the single-gait policy.
- The Cassie 100 m paper's extracted finishing times (24.37 s best) differ from the widely reported Guinness figure of 24.73 s; I could not reconcile which run was the record from the fetched text.

---

## Q4. CPG-RL (Bellegarda & Ijspeert 2022) and gait-transition follow-ups (DeepTransition, AllGaits, Yang 2021)

### Takeaway
CPG-RL policies output only oscillator amplitude μ and frequency ω (≤4.5 Hz; ≤8 Hz in AllGaits; ≤40 rad/s in DeepTransition), with the CPG states fed back as observations; rewards are a handful of exp-kernel tracking terms plus power; the gait is set by the oscillator coupling matrix (AllGaits) or emerges (CPG-RL trot ≈2 Hz, DeepTransition walk→trot→pronk). These controllers top out at 0.8–3 m/s and are relevant mainly for the clock-as-state design and the viability/CoT explanation of gait transitions.

### Cited Findings

CPG-RL (Unitree A1)
- Oscillator (no inter-limb coupling): r̈ = a(a/4 (μ − r) − ṙ), a = 150; θ̇ = ω; φ̇ = ψ. Foot mapping: x = −d_step (r − 1) cos θ cos φ; y = −d_step (r − 1) cos θ sin φ; z = −h + g_c sin θ if sin θ > 0 else −h + g_p sin θ. h = 0.30 m nominal (0.17–0.30 tested), g_c = 0.03–0.12 m. — [ar5iv 2211.00458](https://ar5iv.labs.arxiv.org/html/2211.00458)
- Policy outputs per leg μ ∈ [1, 2], ω ∈ [0, 4.5] Hz, ψ ∈ [−1.5, 1.5]; 12 outputs at 100 Hz; CPG integration and PD torques at 1 kHz, Kp = 100, Kd = 2. — [ar5iv 2211.00458](https://ar5iv.labs.arxiv.org/html/2211.00458)
- Reward (dt = 0.01): v_x tracking 0.75·dt·f(v*_x − v_x); v_y 0.75·dt; yaw 0.5·dt·f(ω*_z − ω_z); −v_z² × 2·dt; −‖ω_xy‖² × 0.05·dt; work −|τ·(q̇_t − q̇_{t−1})| × 0.001·dt; f(x) = exp(−‖x‖²/0.25). — [ar5iv 2211.00458](https://ar5iv.labs.arxiv.org/html/2211.00458)
- Observations include CPG states (r, ṙ, θ, θ̇, φ, φ̇) in all variants; "minimal" = foot contacts + CPG states still tracks 0.5 m/s; removing contacts prevents learning. PPO: 4096 envs, batch 98 304, minibatch 24 576, 5 epochs, clip 0.2, entropy 0.01, γ 0.99, λ 0.95, desired KL 0.01 adaptive; MLP [512, 256, 128] ELU; RTX 3070; trains "within minutes". — [ar5iv 2211.00458](https://ar5iv.labs.arxiv.org/html/2211.00458)
- Gait/speed: emergent approximate trot, ≈0.5 s cycle (≈2 Hz) at 0.8 m/s on hardware (sim period 0.70–0.75 s); training commands 0.2–1 m/s forward, ±1 m/s lateral, ±1 rad/s yaw; hardware 0.3–0.8 m/s with added mass; no bound/pronk reported. DR: friction 0.3–1, limb mass ±20 %, base mass up to 5 kg, pushes 0.5 m/s every 15 s; "randomization is not strictly needed". 13.75 kg load = 115 % of nominal mass. — [ar5iv 2211.00458](https://ar5iv.labs.arxiv.org/html/2211.00458)

DeepTransition (Shafiee, Bellegarda, Ijspeert 2023 / Nat. Commun. 2024, A1)
- Coupled oscillators: θ̇_i = ω_i + Σ_j r_j w_ij sin(θ_j − θ_i − φ_ij); r̈_i = α(α/4 (μ_i − r_i) − ṙ_i). Policy outputs a = [μ, ω, x_off] ∈ ℝ¹² with μ ∈ [0.5, 4], ω ∈ [0, 40] rad/s, x_off ∈ [−7, 7] cm; 100 Hz. Observations: body orientation, lin/ang velocity, joint pos/vel, foot contact booleans, previous action, CPG states {r, ṙ, θ, θ̇}, velocity command; plus LiDAR/height map for gaps. — [ar5iv 2306.07419](https://ar5iv.labs.arxiv.org/html/2306.07419)
- Reward components: viability (forward progress + velocity tracking on flat), cost of transport (power), peak contact force above 180 N, base orientation; weights described as high / medium (≈50 %) / low (≈1 %); best setting "high viability, low CoT, low peak-force". Code `quadruped_config.py` reward scales: tracking_lin_vel 0.01, orientation −20, orientation_yaw −30.003, energy −0.001, locomotion_distance 800.7230, feet_contact_forces −0.01, max_contact_force 180, only_positive_rewards False; num_envs 2048 (README example 4096, 3000 iterations, "less than two hours"); decimation 10 at sim dt 0.001 (100 Hz); friction 0.2–1.5; added mass −1 to 6 kg; lr 1e-3, 24 steps/env/iter. — [ar5iv 2306.07419](https://ar5iv.labs.arxiv.org/html/2306.07419); [MiladShafiee/DeepTransition quadruped_config.py](https://github.com/MiladShafiee/DeepTransition/blob/main/legged_gym/legged_gym/envs/base/quadruped_config.py)
- Transitions: flat-terrain training ranges 0.3–1.0 m/s (walk) and 0.9–2.1 m/s (trot); "walk-trot gait transition for quadruped robots on flat terrain improves both viability and energy efficiency"; trot→pronk for gaps up to 30 cm (83.3 % body length) at over 1.3 m/s on hardware (Fr 0.574), ≈1.2 m/s sim average, up to 1.5 m/s despite a 1 m/s command cap; "viability is the dominant criteria for gait transitions". — [arXiv 2306.07419](https://arxiv.org/abs/2306.07419); [ar5iv 2306.07419](https://ar5iv.labs.arxiv.org/html/2306.07419)

AllGaits (Bellegarda/Shafiee/Ijspeert 2024, Go1)
- Policy modulates μ ∈ [1, 2], ω ∈ [0, 8] Hz (8-d action); gait set by coupling matrix Φ, not observed by the policy, resampled every 3 s; 9 gaits: walk, amble, trot, pace, bound, pronk, canter, transverse gallop, rotary gallop; "transition between any gaits at any velocity, just by re-sampling the coupling matrix". Reward (dt = 0.01, f(x) = exp(−‖x‖²/0.25)): 3·dt·f(v*_x − v_x); −2·dt·‖v_yz‖²; −0.1·dt·‖ω_xyz‖²; −0.001·dt·|τ·q̇|. Commands 0.2–3 m/s; evaluation sweep 0.3–3.0 m/s; hardware top speed not stated; 4096 envs, RTX 3090, "within minutes"; DR: Kp 30–100, Kd 0.5–2, link mass 70–130 %, base mass 0–5 kg, friction 0.3–1, pushes 0.5 m/s / 15 s; episodes 20 s, reset on base or thigh contact. — [arXiv 2411.04787 HTML](https://arxiv.org/html/2411.04787)

Yang et al. 2021, "Fast and Efficient Locomotion via Learned Gait Transitions" (A1, 15 kg)
- Gait policy at 20 Hz outputs [f, p_swing, θ2, θ3, θ4] with 0 < f ≤ 4 Hz, p_swing ∈ (0,1), θ ∈ [0, 2π]; convex MPC at 500 Hz. Reward = survival bonus c = 3 − w_v (1) × speed penalty − w_e (0.37) × CoT (α = 0.3); desired speed ramps 1 m/s² to 2.5 m/s. Real robot 2.5 m/s; learned gaits: walk < ≈0.9 m/s, trot 0.9–1.8 m/s, fly-trot ≥ ≈1.8 m/s with "airborne-phases" (p_swing > 0.5); reference fly-trot f = 4 Hz, p_swing = 0.6; galloping "about 30 % less efficient than fly-trot"; CMA-ES 1.5 M steps, ≈2 h on 32 cores (PPO ≈12 h, SAC ≈40 h); end-to-end joint-space baseline "only learns to stand", PMTG baseline "unnatural three-legged gait". — [ar5iv 2104.04644](https://ar5iv.labs.arxiv.org/html/2104.04644)

### Inferences
- In all Ijspeert-group work the "clock" is a dynamical state the policy both drives and observes; frequency limits (4.5 Hz, 8 Hz, 6.4 Hz) bound the achievable stride rate, and the −2·dt·v_z² / −‖v_yz‖² terms are kept even for pronk/gallop.
- Yang's hand-tuned fly-trot (4 Hz, 60 % swing) is the only quantitative duty-factor/frequency pair for an airborne quadruped gait at ≈2–2.5 m/s found in this set.

### Gaps
- DeepTransition's exact reward weights are in its supplementary material (not fetched); the repo values above may be the gap-crossing config rather than the flat-terrain one.
- AllGaits gives no per-gait frequency or duty factor numbers in text (figure only) and no hardware top speed.

---

## Q5. RL quadrupeds above 4 m/s and what rewards produced them

### Takeaway
The only RL quadrupeds documented above 4 m/s on hardware are KAIST HOUND (45 kg): 6.5 m/s on a treadmill with a trot-like diagonal-pair gait reward and motor-operating-region torque clipping, and 4.67 m/s with an imposed rotary gallop via barrier-style rewards; the 5.0 m/s "Mini-Cheetah-like" IRRL result is simulation, Bellegarda's >4 m/s A1 is sim-to-sim, S-Cheetah's 6.9 m/s is Isaac-Sim-only, and Unitree's B2 ">6 m/s" is a spec-sheet claim with no published RL recipe.

### Cited Findings

KAIST HOUND, actuator-constrained RL (Shin, Song, Ji, Park 2023)
- 45 kg; treadmill 6.5 m/s with MOR constraint (7 m/s failed: "pushed backward and its feet left the treadmill"); without MOR best 4.5 m/s in Table II (text: "fell while the robot was running at 5 m/s"); both policies reach 6.5 m/s in sim; outdoor track 5.9 m/s (estimator) and 100 m in 19.87 s; 0 → 6.5 m/s in 8 s, 35 s on treadmill; CoT 0.29 at 6.5 m/s; previous RL record cited as 5 m/s. — [arXiv 2312.17507 HTML](https://arxiv.org/html/2312.17507); [Korea Times](https://koreatimes.co.kr/amp/business/20231217/kaists-ai-robot-breaks-100-meter-world-record)
- Gait: not named; Fig. 8 caption gives one cycle = 0.25 s (≈4 Hz); the gait reward "pairs RR with FL and RL with FR", i.e. diagonal-pair alternation; no clock/phase input; no flight-phase or duty-factor numbers. — [arXiv 2312.17507 HTML](https://arxiv.org/html/2312.17507)
- Reward table: linear velocity C_V·exp(−‖v_xy,des − v_xy‖²), C_V = 6.0; angular C_θ̇·exp(−1.5(θ̇_z,des − θ̇_z)²), C_θ̇ = 3.0; contact velocity C_contact·k_contact·‖v_f,z,i‖², C_contact = −6.0 (k_contact = 1 only in the step before contact); foot slip −0.16·C_f,i·‖v_f,xy,i‖²; foot clearance C·(¬C_f,i)·(p_f,z,i − p_f,z,des)²·‖v_f,xy,i‖^0.5 (coefficient not listed); orientation −3.0·angle²; torque −2e-4·‖τ‖²; joint position −0.75·‖q − q_nominal‖²; joint speed −3e-4·‖q̇‖²; joint acceleration −0.67e-2·‖q̇_t − q̇_{t−1}‖²; action smoothness 1: −2.5·‖q^des_t − q^des_{t−1}‖²; smoothness 2: −0.8·‖q^des_t − 2q^des_{t−1} + q^des_{t−2}‖²; base motion −4·(0.8 V_z² + 0.2|θ̇_x| + 0.2|θ̇_y|); gait C_gait = 1.2 when diagonal-pair contact patterns match. — [arXiv 2312.17507 HTML](https://arxiv.org/html/2312.17507)
- Control 100 Hz; Kp = 50 N·m/rad, Kd = 1.0; estimator outputs body linear velocity, foot height, contact probability appended to raw proprioception; policy/value [256, 128, 64], estimator [256, 128]; 400 envs, 4 s episodes, 160 000 samples/iteration, ≈6 h on RTX 3080 Ti, RaiSim; DR on body mass, inertia, COM. — [arXiv 2312.17507 HTML](https://arxiv.org/html/2312.17507)
- Curriculum: forward command starts U(−0.3, 1.5) m/s and is broadened progressively to U(−1.4, 7.0) m/s; 25 % of episodes start from the previous episode's final state (command change capped at 2 m/s), 75 % from standstill with the command ramped over the first second; "linear and angular velocity reward weights were increased gradually". — [arXiv 2312.17507 HTML](https://arxiv.org/html/2312.17507)
- MOR: −V_bus ≤ (R/K_t)·τ + (1/K_v)·ω ≤ V_bus plus τ ≤ τ_peak (where current–torque deviates 20 % from linear); joint torques mapped to motor space via the gearbox matrix, clipped to the MOR boundary in sim, mapped back; hardware takes current commands via a quadratic torque→current fit; "higher speeds bring larger penalties (torque, joint speed), so the robot tends to abandon command tracking" — fix was raising the tracking weights, not relaxing penalties. — [arXiv 2312.17507 HTML](https://arxiv.org/html/2312.17507)

KAIST HOUND, barrier-based style rewards (2024): 4.67 m/s gallop
- "galloping at 4.67 m/s"; fast running uses a rotary gallop with T = 0.72 s and phase offsets [0, 0.2T, 0.7T, 0.5T] for (RH, LH, RF, LF); above 1.75 m/s stance time T_st = L/v_x with L = 0.63 m, swing fixed 0.36 s, offsets [0, 0.4T_st, 0.5T + 0.4T_st, 0.5T]; measured stance 0.11 s at 4.67 m/s (desirable range [0.10, 0.19] s). High-step gait: transverse gallop T = 0.82 s, offsets [0, 0.2T, 0.5T, 0.7T]. — [arXiv 2409.15780v1 HTML](https://arxiv.org/html/2409.15780v1)
- Barrier: B(z;δ) = log z for z > δ, else log δ − ½[((z − 2δ)/δ)² − 1]; R_barrier = Σ_k α_k [B(−d_lower,k + C_k; δ_k) + B(d_upper,k − C_k; δ_k)], α_k = 0.1. Gait constraint f_i = g_i(t) if in contact else −g_i(t), g_i(t) = sin(2π(t/T + φ_i)), bound f_i ≥ −0.6 (−0.3 for fast gallop), δ = 0.1. Foot clearance l_i = p_i − (max(H_sample,i) + p_des), p_des = 0.15 m, bound −0.08, δ = 0.01. R_standard = r_pos·exp(0.2·r_neg) (velocity tracking positive; slip, torque, smoothness, orientation, foot position negative; weights not given). Bounds: joint velocity ±8 rad/s quadruped (±16 rad/s for fast running), pitch-velocity bounds expanded above 3.0 m/s, v_z ±0.2 m/s, ω_x ±0.3 rad/s, v_x error ±0.4 m/s, front body height 0.52–0.66 m. Phase input sin(2πt/T), cos(2πt/T). 10 000 iterations, ≈5 h, 400 envs, batch 160 000, RaiSim, RTX 3080 Ti. — [arXiv 2409.15780v1 HTML](https://arxiv.org/html/2409.15780v1)

IRRL (Jin et al., Nature Machine Intelligence 2022): 5.0 m/s
- "we are able to demonstrate a stable running speed of 5.0 m s–1 for a MIT-MiniCheetah-like robot" via imitation-relaxation RL that "optimize[s] the objectives in stages". — [Nature MI](https://www.nature.com/articles/s42256-022-00576-3)
- The 5.0 m/s came from simulation plus a stochastic stability analysis; the article says real-hardware testing is future work; method = motion imitation as an initial estimate, easy-to-hard learning, reward reshaping ("reshape the final reward function to avoid the influence of local extremum"), a "characteristic hyperplane" for exploring reward weights. Mass, gait, and weights not given. — [TechXplore](https://techxplore.com/news/2023-01-imitation-relaxation-framework-four-legged-robot-locomotion.html)

Bellegarda et al. 2021/IROS 2022, Cartesian-space running (A1)
- Training commands 0.7–4 m/s; Gazebo sim-to-sim "over 4 m/s without a load", 3.5 m/s with 10 kg; hardware "bounds at 2 m/s with a 5 kg load"; galloping and bounding emerged in sim, "natural-looking bounding gait" on hardware; no gait frequency reported. — [ar5iv 2103.06484](https://ar5iv.labs.arxiv.org/html/2103.06484)
- Reward (Table I): velocity tracking 0.1·(1 − |v_base − v_des|); feet swing 0.2·Σ_i (t_i^k − t_i^{k−1} − 0.5); energy −0.008·∫|τ·q̇|dt per 1 s; orientation −0.1·‖quat − (0,0,0,1)‖; lateral drift −0.1·|y|; height −0.1·|z − 0.3|; fall −10. Actions: 12 Cartesian foot targets, x ∈ [−0.2, 0.2], y ∈ [−0.05, 0.05], z ∈ [−0.33, −0.15] m at 100 Hz; Cartesian PD at 1 kHz, Kp = 500·I, Kd = 10·I, joint damping 5. PPO: horizon 4096, lr 1e-4, 10 epochs, minibatch 128, γ 0.99, λ 0.95, clip 0.2; LSTM 128 + FC 128; converges "within a few million timesteps". DR: link masses 80–120 %, friction 0.5–1, payload 0–5 kg (p = 0.8). Joint-space baselines ran similar sim speeds but "unnatural-looking gaits" and 0–90 % Gazebo transfer. — [ar5iv 2103.06484](https://ar5iv.labs.arxiv.org/html/2103.06484)

S-Cheetah (2026, 3-DOF spine, 20 kg, 0.58 m leg)
- 6.9 m/s in Isaac Sim, 6.0 m/s in MuJoCo, no hardware; emergent rotary G2 gallop with two aerial phases, footfall LH→RH→RF→LF; gait reward per ipsilateral pair r_pair = exp(−Δδ²/σ²) (Δδ = shortest phase distance to target offset δ*), r_gait = r_front·r_rear, plus air-time and velocity tracking auxiliaries (weights not given); 15 joint targets at 50 Hz; curriculum: command ranges start at 10 % of full and grow by 0.1 per iteration when mean tracking reward > 80 % (linear) / 60 % (angular); RSL-RL PPO, hyperparameters not reported. — [arXiv 2605.27909 HTML](https://arxiv.org/html/2605.27909)

Other claims
- Unitree B2 spec: "Max Running Speed ＞6m/s", joint torque about 360 N·m; a third-party tutorial lists 5 m/s; no paper found demonstrating an RL policy at 6 m/s on B2. — [Unitree B2](https://www.unitree.com/b2/); [docs.quadruped.de](https://www.docs.quadruped.de/projects/b2/html/index.html)
- Torque-driven RL on Unitree B1: 3.5 m/s and 1.5 rad/s in sim; 4096 envs on RTX 3090; commands (−2.0, 3.0) m/s. — [arXiv 2607.18365](https://arxiv.org/pdf/2607.18365)
- Go2: no measured RL hardware top speed found; a sim-only project reports 0.5–2.5 m/s running in Genesis. — [MSakai-1/go2-running](https://github.com/MSakai-1/go2-running)
- Search-snippet only (not fetched): APT-RL (Science Robotics 2026) reports HOUND at 4.25 m/s over a 60 cm step and 6 m/s in a drop-down transition. — [Science Robotics](https://www.science.org/doi/10.1126/scirobotics.adz7397)

### Inferences
- Froude numbers (inferred from cited speed and leg length): Mini Cheetah 3.9 m/s / 0.30 m → 5.2 (paper says 5.1); Mini Cheetah sim 5.46 m/s → 10.1; S-Cheetah sim 6.9 m/s / 0.58 m → 8.4. HOUND leg length is not reported, so its Fr cannot be computed; its stance length L = 0.63 m and body height 0.52–0.66 m suggest l ≈ 0.5–0.6 m, giving Fr ≈ 7–8.6 at 6.5 m/s (unverified).
- Scaling to a 22.9 kg, 0.3 m-leg robot by Fr: Fr 5.1 → 3.9 m/s; Fr 8 → 4.9 m/s; Fr 10 → 5.4 m/s. These are kinematic ceilings; HOUND's recipe implies that above ≈Fr 5 the binding constraint is the motor torque–speed curve, hence its MOR clipping.
- HOUND's 6.5 m/s used a trot-like (diagonal pair) gait reward at ≈4 Hz, not a gallop; its 4.67 m/s gallop came from a separate, slower run. Across this set, galloping was never the fastest hardware result.

### Gaps
- IRRL full text (reward table, relaxation schedule, robot mass) is paywalled; only the abstract and a news article were accessible.
- HOUND's leg length, flight fraction and duty factor at 6.5 m/s are not reported.
- No paper found that reports an RL hardware top speed for Go2, B2, Spot or ANYmal above 4 m/s.

---

## Q6. Rewards that encourage flight / long strides, and what is relaxed at speed

### Takeaway
Only two mechanisms produce flight in the surveyed work: an air-time bonus paid at touchdown (legged_gym (t_air − 0.5 s) × ≈0.02/step; Bellegarda's step-period term), or a contact schedule imposed through a clock (WTW pronk, Siekmann r > 0.5, barrier-style gallop with 0.11 s stance / 0.36 s swing). Every group kept a vertical-velocity penalty (−0.04·v_z² per step at MIT, −4·0.8·V_z² at KAIST, −2·dt·v_z² at EPFL); what was relaxed at speed was joint-velocity bounds (±8 → ±16 rad/s), pitch-rate bounds above 3 m/s, and tracking weights being raised rather than penalties lowered.

### Cited Findings

Air-time style terms
- legged_gym baseline: `rew_airTime = torch.sum((self.feet_air_time - 0.5) * first_contact, dim=1); rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1`; scale `feet_air_time = 1.0` (base), `2.0` (ANYmal-C flat); `tracking_sigma = 0.25`; `only_positive_rewards = True`; the legged_gym command curriculum widens lin_vel_x by ±0.5 m/s whenever mean tracking reward exceeds 80 % of its max. — [legged_gym legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py); [anymal_c_flat_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/anymal_c/flat/anymal_c_flat_config.py)
- Rapid Locomotion: same function, scale 1.0 (per-step 0.02), listed in the paper as "foot airtime … +0.02". — [legged_robot.py](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym/envs/base/legged_robot.py); [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824)
- Bellegarda 2021: "Feet swing" 0.2·Σ_i (t_i^k − t_i^{k−1} − 0.5) (time between successive contacts of foot i beyond 0.5 s), alongside velocity 0.1 and energy −0.008; galloping/bounding emerged. — [ar5iv 2103.06484](https://ar5iv.labs.arxiv.org/html/2103.06484)
- Generic air-time with threshold: reward each foot at first contact with Σ f_c·(s − t_h), activated only when commanded speed exceeds a standing threshold. — [arXiv 2606.07506](https://arxiv.org/pdf/2606.07506)
- S-Cheetah: an air-time auxiliary plus the ipsilateral phase-offset kernel exp(−Δδ²/σ²) yields a rotary gallop "including its two distinct aerial phases" as "an emergent optimal solution"; the design deliberately specifies "only the minimal footfall pattern … without prescribing the full gait cycle, duty factor, or stride frequency". — [arXiv 2605.27909 HTML](https://arxiv.org/html/2605.27909)

Clock-imposed flight
- WTW: pronk = offsets (0,0,0) with duration fixed 0.5 → all four feet in swing for half the cycle; footswing height commanded up to 0.25 m (code 0.35 m) with weight −0.6 per step; body height command up to 0.45 m with weight −0.2; frequency up to 4 Hz. — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238); [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)
- Barrier-style gallop: stance 0.11 s / swing 0.36 s at 4.67 m/s; gait-constraint lower bound tightened to −0.3 "for stricter enforcement" for fast running. — [arXiv 2409.15780v1 HTML](https://arxiv.org/html/2409.15780v1)
- Yang: fly-trot airborne phase whenever p_swing > 0.5; reference 4 Hz / 0.6. — [ar5iv 2104.04644](https://ar5iv.labs.arxiv.org/html/2104.04644)
- Symmetry-guided hierarchy: "penalizes high velocity when feet are desired to be stance, and nonzero ground reaction forces (GRFs) when feet are desired to be swing" (search snippet). — [arXiv 2403.10723](https://arxiv.org/html/2403.10723)

Emergent bound at speed from reward design alone
- STL gait paper (Barkour vb, leg 0.41 m, 18 N·m): reward r_t = w_safe·tanh(μ_safety) + w_track·tanh(μ_track) + w_pattern·tanh(μ_pattern) − w_effort·J_τ; bound weights w_track 1.15, w_pattern 1.3 (walk/trot 1.0/1.1), w_effort 1e-6; mode thresholds walk→trot 0.72 m/s, trot→bound 1.75 m/s; "at high commanded velocities the STL policy learns to transition to a bound-like gait, whereas the heuristic-best baseline continues to execute a trot-like gait induced by its static reward design"; CoT at 2.1 m/s 1.1 (STL) vs 1.4 (heuristic), heuristic success 0.0 at 2.1 m/s; no clock input, a mode flag only; PPO 200 M steps, 8192 envs, lr 1.5e-4, γ 0.955, entropy 0.004. — [arXiv 2607.00442v1 HTML](https://arxiv.org/html/2607.00442v1)

Penalties kept or relaxed at speed
- MIT: body sank at speed → added base-height −0.6·(h − 0.30)² and orientation penalties; kept v_z² −0.04 and ω_xy −0.001. — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824)
- KAIST actuator-constrained: base motion −4·(0.8V_z² + 0.2|θ̇_x| + 0.2|θ̇_y|) and joint-position −0.75·‖q − q_nom‖² retained at 6.5 m/s; velocity-tracking weights (6.0, 3.0) "increased gradually" because "higher speeds bring larger penalties (torque, joint speed), so the robot tends to abandon command tracking". — [arXiv 2312.17507 HTML](https://arxiv.org/html/2312.17507)
- KAIST barrier: joint-velocity bound ±8 → ±16 rad/s for fast running; "Pitch velocity bounds are expanded for commands above 3.0 m/s". — [arXiv 2409.15780v1 HTML](https://arxiv.org/html/2409.15780v1)
- EPFL (CPG-RL/AllGaits): −2·dt·v_z² / −2·dt·‖v_yz‖² kept for all gaits including pronk and gallop. — [ar5iv 2211.00458](https://ar5iv.labs.arxiv.org/html/2211.00458); [arXiv 2411.04787 HTML](https://arxiv.org/html/2411.04787)
- Gallop taxonomy (for reward design): rotary vs transverse by the sign of fore/hind lead; gaits with zero, one (gathered or extended) or two flight phases. — [arXiv 2503.13716](https://arxiv.org/pdf/2503.13716)

### Inferences
- The air-time term in the Improbable-AI code only pays at touchdown and only for swings longer than 0.5 s; at 3–4 Hz stride rates a swing of 0.5 s is impossible, so for a fast gait this term is net negative and the policy is pushed toward the "zero-air-time" fixed point unless the tracking reward dominates (it does: 0.02 + 0.01 vs −0.02·(t_air − 0.5)). This is consistent with no group reporting a flight phase from this term alone at high speed.
- A tractable flight-encouraging design that appears in the cited work is: (a) command/clock-defined stance fraction < 0.5 (Yang 0.6 swing; barrier 0.11 s stance / 0.36 s swing ≈ 0.23 duty) with contact-shaped force/velocity gates, and (b) a weak v_z penalty (−4e-4 to −0.04 per step) rather than a base-height tracking term, since (h − h₀)² directly opposes the vertical excursion of a bound/gallop.

### Gaps
- No paper in this set quantifies the flight fraction of a quadruped RL gait above 4 m/s.
- S-Cheetah's air-time weight and σ are not given; the Biomimetics 2024 A1 running paper (possible flight-phase reward) was bot-walled on PMC and 403 on MDPI.

---

## Q7. Training a fast gait from a converged policy vs from scratch; policies stuck in a gait

### Takeaway
No paper was found that directly measures "warm-start a converged trot and try to reach a gallop"; the closest evidence is (a) WTW's statement that a gait-free policy "will simply converge to one at random", (b) the STL paper's heuristic baseline that stays in trot up to 2.1 m/s where it fails, (c) PPF's observation that unconstrained RL fine-tuning of a pretrained walking policy causes catastrophic forgetting/style drift, and (d) the two fastest results (HOUND, IRRL) both using staged from-scratch schedules (progressively widened commands, gradually raised tracking weights, imitation-then-relaxation) rather than fine-tuning.

### Cited Findings
- WTW: "the gait-free policy will simply converge to one at random"; single-task training picks one behaviour and "generalizes in a fixed way". — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238)
- STL gait paper: "heuristic rewards based on forward velocity, energy consumption, and posture regularization, can be sufficient for learning a single dominant gait such as trotting; yet, the same static rewards may fail to induce distinct gait regimes or smooth transitions"; heuristic-best stays trot-like and reaches 0.0 success at 2.1 m/s. — [arXiv 2607.00442v1 HTML](https://arxiv.org/html/2607.00442v1)
- Hierarchical multi-gait RL: "policies often converge to a single gait, leading to suboptimal performance"; remedy is a trajectory generator with explicit gait information "as a memory mechanism" providing a warm start. — [ResearchGate](https://www.researchgate.net/publication/373919512_Learning_Multiple-Gait_Quadrupedal_Locomotion_via_Hierarchical_Reinforcement_Learning)
- Multimodal bipedal policies: "catastrophic forgetting and remembering … causing mode collapse and aliasing" is named as the major obstacle to multi-behaviour RL policies. — [arXiv 2303.05711](https://arxiv.org/pdf/2303.05711)
- PPF (Digit humanoid): "IFM often suffers from catastrophic forgetting during the fine-tuning phase due to unconstrained policy optimization"; the fine-tuned policy drifted to inward foot swing / narrower stance, foot collisions, 40 % hardware success; regularizer weight w(s) = w₀·exp(−ż²/δ), w₀ = 5, δ = 0.0159, Lipschitz α = 1e-4; stage 1 DAgger 380 iterations / 9.12 M samples / 5 h 26 min, stage 2 PPO 10 000 iterations / ≈400 M samples / 31 h 33 min; PureRL (no pretraining) reached the same sim terrain level but 85/60/0 % transfer success at 10/12/14° and failed all hardware tests; no scratch-vs-fine-tune wall-clock comparison. — [arXiv 2504.09833v2 HTML](https://arxiv.org/html/2504.09833v2)
- L3P: fine-tunes only encoder/decoder around a frozen latent policy to avoid "catastrophic forgetting". — [arXiv 2503.17626](https://arxiv.org/pdf/2503.17626)
- Parkour in the Wild: RL fine-tuning of distilled policies "tends to be unstable", "performance of the policy steadily degrades once the RL loss is introduced", requiring conservative hyperparameters. — [ResearchGate](https://www.researchgate.net/publication/391856698_Parkour_in_the_Wild_Learning_a_General_and_Extensible_Agile_Locomotion_Policy_Using_Multi-expert_Distillation_and_RL_Fine-tuning)
- SENSE-STEP: after BC warm start "the actor's weights are frozen to preserve the learned reference gait and to prevent premature degradation caused by an initially untrained critic", with a decaying critic learning rate. — [arXiv 2602.13078](https://arxiv.org/pdf/2602.13078)
- Real-world fine-tuning (Smith et al.): REDQ fine-tuning "initially showed reduced performance but consistently improved with additional data"; retention of prior skills not addressed. — [arXiv 2110.05457](https://arxiv.org/pdf/2110.05457)
- Yang et al.: the gait policy "fails to learn a distinctive walking gait at the lower speeds" though it changes stepping frequency and swing ratio; end-to-end baseline "only learns to stand". — [ResearchGate](https://www.researchgate.net/publication/350835160_Fast_and_Efficient_Locomotion_via_Learned_Gait_Transitions); [ar5iv 2104.04644](https://ar5iv.labs.arxiv.org/html/2104.04644)
- Staged from-scratch recipes that reached the highest speeds: HOUND widened commands U(−0.3, 1.5) → U(−1.4, 7.0) m/s, continued 25 % of episodes from the previous final state, ramped commands over 1 s from standstill, and raised tracking weights during training; IRRL imitates first then relaxes objectives in stages and reshapes "the final reward function to avoid the influence of local extremum". — [arXiv 2312.17507 HTML](https://arxiv.org/html/2312.17507); [TechXplore](https://techxplore.com/news/2023-01-imitation-relaxation-framework-four-legged-robot-locomotion.html)
- Both Improbable-AI codebases support `resume = True` with `resume_curriculum = True` (restarting the velocity grid where the prior run left off), but neither paper reports a warm-started run. — [ppo_cse/__init__.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym_learn/ppo_cse/__init__.py)

### Inferences
- The literature pattern is consistent: with static reward tables, PPO settles into one gait basin and stays there as commanded speed rises (trot-like at 2.1 m/s in the STL baseline; trot-like at 6.5 m/s for HOUND). Switching basin has been achieved only by changing the reward's gait specification (clock offsets, STL patterns, phase-offset kernels) or by hierarchical gait variables, not by continuing PPO on the old policy with new weights.
- PPF/Parkour/SENSE-STEP evidence implies that fine-tuning a converged policy drifts it (often toward narrower, lower-quality motion) rather than leaving it stuck; both failure modes argue for re-training from scratch with the target gait specified from the first iteration, using HOUND-style command widening and tracking-weight ramps.

### Gaps
- No quantitative study found of warm-starting a quadruped running policy into a different gait (success rate, iterations to switch); this is an open hole in the literature as of 2026-11.
- No paper reports how many PPO iterations a converged trot policy needs before it changes gait when clock offsets are switched, so the cost of "re-teaching" vs "re-training" is unmeasured.
