# Gait-conditioned / clock-driven RL locomotion policies: how a target gait is imposed, and how transitions are handled

Scope: mechanisms used to make an RL policy follow a *specified* gait (trot, pace, bound, pronk, gallop; chosen frequency, duty factor, phase offsets) and switch between gaits. Sources are arXiv full texts, public code (Improbable-AI/walk-these-ways, read verbatim from the `master` branch on 2026-11-06) and RA-L/ICRA/CoRL/Nature papers 2020-2026. Formulas are quoted as printed; anything I derived is labelled **[inference]**. Robot masses are given where the source states them. The last section maps every mechanism onto the user's 22.9 kg wheeled quadruped (~0.3 m legs, 0.086 m wheels, wheels-only top speed ~3.9 m/s).

Notation used throughout: per-leg phase φ_i ∈ [0,1) (or [0,2π)), duty factor β (stance fraction), gait frequency f (Hz), period T = 1/f, C_i ∈ [0,1] = desired contact probability for foot i, F_i = foot contact-force norm, v_i = foot velocity norm.

---

## Q1. Siekmann et al. 2021 (Cassie, "Sim-to-Real Learning of All Common Bipedal Gaits via Periodic Reward Composition")

### Takeaway
The reward is a biased sum of (coefficient × *expected* phase-indicator × measured quantity) terms; the two indicators are "penalise foot force in swing" and "penalise foot velocity in stance", with the indicator's expectation computed from von Mises-distributed phase boundaries so the reward is smooth in phase. The policy sees two sine clock inputs (one per leg, offset by θ_left/θ_right) plus the swing/stance ratio; walk, run, hop, skip and gallop are all selected by the pair (θ_left−θ_right, swing ratio) alone. The paper gives no numeric speeds and no numeric κ in the text I could read.

### Cited Findings
- Total reward: R(s,φ) = β + Σ_i R_i(s,φ), with R_i(s,φ) = c_i · I_i(φ) · q_i(s); c_i is a phase coefficient, I_i(φ) a binary phase indicator, q_i(s) a measurement (e.g. norm of a foot force). — [Siekmann et al., arXiv 2011.01387 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2011.01387)
- Probabilistic indicator: P(I_i = 1) = P(A_i < φ < B_i) = P(A_i < φ)·(1 − P(B_i < φ)), with A_i ~ Φ(2π·a_i, κ) and B_i ~ Φ(2π·b_i, κ) (von Mises with shared concentration κ). The RL reward uses the expectation: E[R(s,φ)] = Σ_i c_i · E[I_i(φ)] · q_i(s) + β. — [Siekmann et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2011.01387)
- Coefficients: c_swing_frc = −1, c_swing_spd = 0; c_stance_spd = −1, c_stance_frc = 0 ("penalize foot forces and ignore foot velocities" in swing; the reverse in stance). q_frc = norm of foot force, q_spd = norm of foot velocity. — [Siekmann et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2011.01387); same wording in the [arXiv PDF](https://arxiv.org/pdf/2011.01387)
- Swing lasts a fraction r of the cycle, stance 1 − r, r ∈ (0,1). Bipedal composition: E[R_bipedal] = E[C_frc(φ+θ_left)]·q_left_frc + E[C_frc(φ+θ_right)]·q_right_frc + E[C_spd(φ+θ_left)]·q_left_spd + E[C_spd(φ+θ_right)]·q_right_spd. — [Siekmann et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2011.01387)
- Clock input to the policy: p = {sin(2π(φ+θ_left)/L), sin(2π(φ+θ_right)/L)}, L = number of timesteps in a cycle; the policy also receives the ratio(s) r. The paper does not mention cosine inputs. — [Siekmann et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2011.01387)
- Gait selection by offsets (Fig. 4, qualitative): hop |θ_left − θ_right| ≈ 0; walk and run ≈ 0.5; gallop = offsets between hop and walk/run; skip = four phases per component with offset ≈ 0.5. Normal locomotion uses swing/stance ratios in [0.35, 0.7]; standing is swing ratio ≈ 0 with a sigmoid threshold at 0.15. — [Siekmann et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2011.01387)
- Full reward of the generic 2-beat policy: 0.400·E[R_bipedal] + 0.300·R_cmd + 0.100·R_smooth + 0.100·(ω−1)·q_standing + 0.100·(−1)·q_hop_sym + 1. Command/smoothness measurements: q_ẋ = 1 − exp(−2ω|ẋ_des − ẋ|) (and y); q_orientation = 1 − exp(−3(1 − (quat_actualᵀ quat_des)²)); action difference 1 − exp(−5‖a_t − a_{t−1}‖); torque 1 − exp(−0.05‖τ‖); pelvis acc/rot 1 − exp(−0.10(‖pelvis_rot‖ + ‖pelvis_acc‖)). Terms multiplied by ω (speed command magnitude) are not enforced when ω ≈ 0. — [Siekmann et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2011.01387)
- Policy at 40 Hz, PD at 2000 Hz; speed commands "randomized during training" (no numeric range). Demonstrated: single-gait hopping, walking, skipping; one multi-gait policy hopping, galloping, running and walking; outdoors hopping on/off a sidewalk, running over bumps, descending five stairs running. — [Siekmann et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2011.01387)
- Reported failure: when both cycle offsets and phase ratios were varied during training, policies could end up "asymmetrically walking instead of hopping" or as a "fusion of all the different commanded gaits"; generic policies tended to stutter instead of hopping with feet together, which motivated the hop-symmetry term. — [Siekmann et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2011.01387)
- Why the clock must be observed: "To prevent the RL environment from becoming non-stationary, some information about the periodic reward function must be present in the state provided to the policy." — [search summary of arXiv 2011.01387](https://arxiv.org/abs/2011.01387)
- A follow-up (Learning Bipedal Walking on Planned Footsteps) notes that the scalar phase φ ∈ [0,1) can be given as one scalar but they instead use "a bijective projection of φ to a 2D unit cycle" (sin/cos). — [arXiv 2207.12644 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2207.12644)
- Code: no official periodic-reward repo surfaced; the paper references the Cassie MuJoCo sim at osudrl/cassie-mujoco-sim; a third-party reimplementation exists (WooQi57/sin-cassie-rl). — [search results](https://github.com/osudrl)

### Inferences
- **[inference]** Because the indicator expectation is a product of two von Mises CDFs, the reward has *no* hard dead zone: it ramps smoothly over a width set by κ. Walk-These-Ways copies this exactly (see Q2) and uses κ = 0.07 cycle-fraction with a Normal CDF, so the usable value of κ is in that range if a von Mises/Normal approximation is used.
- **[inference]** The two-clock design (one sine per leg, phase offset per leg) is what every quadruped paper below generalises to four clocks.

### Gaps
- Numeric κ, cycle time / stepping frequency, and commanded speed range for Cassie are not in the readable text (my local PDF text extraction failed; ar5iv rendering omits them). No statement about policies ignoring the clock or phase-locking failures.
- The OSU Dynamic Robotics Lab thesis "Reinforcement Learning for Robust and Adaptive Quadruped Locomotion" (ir.library.oregonstate.edu/downloads/bv73c850z) likely applies this reward to a quadruped, but the fetch returned only PDF bytes and extraction failed; unverified.

---

## Q2. Margolis & Agrawal 2022, "Walk These Ways" (Unitree Go1, ~13 kg per [arXiv 2308.03014](https://arxiv.org/html/2308.03014v1) which uses the same robot)

### Takeaway
Gait = (f, θ1, θ2, θ3, duration) command. Four per-foot clocks are built by adding the three offsets to one global counter; desired contact probability is a double-Normal-CDF window (κ = 0.07) over the first half of each foot's cycle; two rewards tie contact force (swing) and foot velocity (stance) to that probability with σ_force = 100, σ_vel = 10 and scale 4.0 each; a Raibert-heuristic footstep term (−10) and a phase-shaped foot-clearance term (−30) add the dense kinematic shaping; the whole reward is r_pos · exp(r_neg / 0.02). Trot/pronk/pace/bound all transferred to hardware; no per-gait top speed is reported.

### Cited Findings (paper)
- Behaviour vector b = (θ1, θ2, θ3, f, h_z, φ_pitch, s_y, h_z^f). Training ranges (Table 5): v_x curriculum initial [−1,1] up to [−3,3] m/s; v_y [−0.6,0.6]; ω_z initial [−1,1] up to [−5,5] rad/s; f = 1.5–4.0 Hz; θ1,θ2,θ3 ∈ [0,1]; body height 0.10–0.45 m; pitch −0.4–0.4 rad; stance width 0.05–0.45 m; footswing height 0.03–0.25 m. — [Walk These Ways (ar5iv)](https://ar5iv.labs.arxiv.org/html/2212.03238)
- Gait offsets: pronk (0,0,0), trot (0.5,0,0), bound (0,0.5,0), pace (0,0,0.5); the paper says θ "can express all two-beat quadrupedal contact patterns" and gives (0.25,0,0) as a continuous interpolation (described in the extraction as "galloping"). Counter advances by f/f_π per control step. — [Walk These Ways (ar5iv)](https://ar5iv.labs.arxiv.org/html/2212.03238)
- Desired contact state C = Φ(t_foot,σ)(1 − Φ(t_foot − 0.5,σ)) + Φ(t_foot − 1,σ)(1 − Φ(t_foot − 1.5,σ)), "approximates the von Mises distribution used in prior work" (i.e. Siekmann). — [Walk These Ways (ar5iv)](https://ar5iv.labs.arxiv.org/html/2212.03238)
- Reward structure: r = r_task · exp(c_aux · r_aux), c_aux = 0.02, r_task = sum of positive terms, r_aux = sum of negative terms. Task weights: xy-velocity tracking 0.02, yaw tracking 0.01. Augmented (behaviour) weights: swing-phase force tracking −0.08, stance-phase velocity tracking −0.08, body height −0.2, pitch −0.1, Raibert footswing/stance-width −0.2, footswing height −0.6. Fixed aux: z-vel −4e−4, roll-pitch vel −2e−5, foot slip −8e−4, thigh/calf collision −0.02, joint limit −0.2, torque −2e−5, joint vel −2e−5, joint acc −5e−9, action smoothing 1st/2nd −2e−3 each. — [Walk These Ways (ar5iv)](https://ar5iv.labs.arxiv.org/html/2212.03238)
- Results/failures: "all gait parameters are consistently tracked after sim-to-real transfer"; Fig. 2 shows real-robot switching among trot, pronk, pace, bound; the agile leap uses pronking at 2 Hz on hardware; the leap reaches a 3 m/s command at a trot. "Low frequency (2 Hz) makes high speeds less attainable." Pacing and bounding emerge later in training than trotting and pronking. The gait-free baseline tracks flat-ground velocity better at high lin/ang velocity combinations (trot yaw tracking 0.70 vs 0.76). Walking forward on platforms fails far more than backward. — [Walk These Ways (ar5iv)](https://ar5iv.labs.arxiv.org/html/2212.03238)

### Cited Findings (code, verbatim from `master`)
Source: [legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py), [corl_rewards.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py), [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py), [legged_robot_config.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot_config.py), [go1_config.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/go1/go1_config.py).

- Clock advance and per-foot phases (`_step_contact_targets`, commands[:,4..8] = frequency, phase θ1, offset θ2, bound θ3, duration):
  ```python
  self.gait_indices = torch.remainder(self.gait_indices + self.dt * frequencies, 1.0)
  foot_indices = [self.gait_indices + phases + offsets + bounds,   # foot 0
                  self.gait_indices + offsets,                     # foot 1
                  self.gait_indices + bounds,                      # foot 2
                  self.gait_indices + phases]                      # foot 3
  self.foot_indices = torch.remainder(torch.cat([...]), 1.0)       # un-remapped copy used by rewards
  ```
  Foot order follows the URDF (`# nominal positions: [FR, FL, RR, RL]` in `_reward_raibert_heuristic`); the `pacing_offset` flag (False in train.py) swaps the middle two. — [legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py)
- Duty-factor warp (stance ↦ [0,0.5), swing ↦ [0.5,1)):
  ```python
  stance_idxs = torch.remainder(idxs, 1) < durations
  swing_idxs  = torch.remainder(idxs, 1) > durations
  idxs[stance_idxs] = torch.remainder(idxs[stance_idxs], 1) * (0.5 / durations[stance_idxs])
  idxs[swing_idxs]  = 0.5 + (torch.remainder(idxs[swing_idxs], 1) - durations[swing_idxs]) * (0.5 / (1 - durations[swing_idxs]))
  ```
  — [legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py)
- Clock observation: `clock_inputs[:, i] = sin(2π · foot_indices[i])` (sine only); `doubletime_clock_inputs` = sin(4π·), `halftime_clock_inputs` = sin(π·) are also computed. `observe_clock_inputs = True`, `observe_gait_commands = True`, `observe_two_prev_actions = True` in train.py; `priv_observe_desired_contact_states` optionally appends C to the privileged obs. — [legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py), [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)
- Desired contact (comment says "von mises" but a Normal CDF is used), κ = `kappa_gait_probs` = 0.07:
  ```python
  smoothing_cdf_start = torch.distributions.normal.Normal(0, kappa).cdf
  C_i = cdf(t_i) * (1 - cdf(t_i - 0.5)) + cdf(t_i - 1) * (1 - cdf(t_i - 0.5 - 1))   # t_i = remainder(foot_indices[i], 1)
  ```
  — [legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py)
- Contact rewards (`corl_rewards.py`):
  ```python
  _reward_tracking_contacts_shaped_force:  reward += -(1 - C_i) * (1 - exp(-F_i**2 / gait_force_sigma));  return reward / 4
  _reward_tracking_contacts_shaped_vel:    reward += -(C_i      * (1 - exp(-v_i**2 / gait_vel_sigma)));   return reward / 4
  ```
  F_i = ‖contact_forces[feet_i]‖ (N), v_i = ‖foot_velocities[i]‖ (3-D, m/s). train.py: `gait_force_sigma = 100.`, `gait_vel_sigma = 10.`, scales `tracking_contacts_shaped_force = 4.0`, `tracking_contacts_shaped_vel = 4.0` (config defaults are 50 and 0.5). — [corl_rewards.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py), [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py), [legged_robot_config.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot_config.py)
- Phase-shaped foot clearance (scale −30.0):
  ```python
  phases = 1 - abs(1.0 - clip((foot_indices * 2.0) - 1.0, 0.0, 1.0) * 2.0)      # triangle: 0 at phase .5, 1 at .75, 0 at 1
  target_height = commands[:, 9] * phases + 0.02                                 # footswing height cmd; 2 cm foot radius
  rew = sum( (target_height - foot_height)**2 * (1 - desired_contact_states) )
  ```
  — [corl_rewards.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py)
- Raibert heuristic (scale −10.0): nominal feet at (±stance_length/2, ±stance_width/2) in the yaw-aligned body frame (defaults 0.45 m, 0.3 m, or commands[:,13]/[:,12]); phase-dependent offset
  ```python
  phases = abs(1.0 - (foot_indices * 2.0)) * 1.0 - 0.5              # +0.5 at phase 0, -0.5 at phase 0.5
  desired_xs_offset = phases * x_vel_des * (0.5 / frequencies)
  desired_ys_offset = phases * (yaw_vel_des * stance_length/2) * (0.5 / frequencies); desired_ys_offset[:, 2:4] *= -1
  reward = sum(square(|desired_footsteps - footsteps_body_frame_xy|))
  ```
  — [corl_rewards.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py)
- Other foot terms: `feet_slip` (−0.04): Σ contact_filt · ‖v_xy‖², contact = F_z > 1 N OR-ed with previous step; `feet_impact_vel` (0 in train.py): contact · clip(prev v_z, −100, 0)²; `feet_contact_forces` (0): Σ clip(F − max_contact_force(100 N), min 0). — [corl_rewards.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py), [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)
- train.py scales: feet_slip −0.04, action_smoothness_1/2 −0.1 each, dof_vel −1e−4, jump 10.0, raibert_heuristic −10.0, feet_clearance_cmd_linear −30.0, orientation_control −5.0, lin_vel_z −0.02, ang_vel_xy −0.001, collision −5.0, feet_air_time 0, base_height_target 0.30; tracking_lin_vel/ang_vel left at config defaults (1.0 / 0.5 in legged_robot_config; 0.8 / 0.5 in go1_config's Cfg block), tracking_sigma 0.25. — [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py), [legged_robot_config.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot_config.py), [go1_config.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/go1/go1_config.py)
- Multiplicative container (`compute_reward`): each term `rew = fn() * scale`; if `sum(rew) >= 0` it accumulates into `rew_buf_pos`, else into `rew_buf_neg`; then with `only_positive_rewards_ji22_style = True`: `rew_buf = rew_buf_pos * exp(rew_buf_neg / sigma_rew_neg)`, `sigma_rew_neg = 0.02` (train.py). — [legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py), [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)
- Command ranges in train.py: lin_vel_x [−1,1] (limit [−5,5] for the curriculum), lin_vel_y [−0.6,0.6], ang_vel_yaw [−1,1] (limit [−5,5]), gait_frequency [2.0,4.0] Hz, gait_phase/offset/bound [0,1], gait_duration [0.5,0.5] (duty fixed at 0.5), footswing_height [0.03,0.35], body_pitch [−0.4,0.4], body_height [−0.25,0.15], stance_width [0.10,0.45], stance_length [0.35,0.45]; `binary_phases = True`, `gaitwise_curricula = True`, `pacing_offset = False`. — [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)
- Gait sampling (`_resample_commands`): envs are split into categories `['pronk','trot','pace','bound']`, each with its own velocity curriculum; `pronk`: cmds 5,6,7 ← (x/2 − 0.25) mod 1; `trot`: cmd5 ← x/2 + 0.25, cmd6 = cmd7 = 0; `pace`: cmd6 ← x/2 + 0.25, cmd5 = cmd7 = 0; `bound`: cmd7 ← x/2 + 0.25, cmd5 = cmd6 = 0; then `binary_phases` rounds cmds 5-7 to {0, 0.5}. — [legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py)
- Control: go1_config `stiffness = 20 N·m/rad`, `damping = 0.5`, `action_scale = 0.25`, `hip_scale_reduction = 0.5`, `decimation = 4`; train.py sets `control_type = "actuator_net"`. — [go1_config.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/go1/go1_config.py), [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)

### Inferences
- **[inference]** With URDF order [FR, FL, RR, RL]: θ1 = 0.5 gives FR,RL vs FL,RR (trot); θ2 = 0.5 gives FR,FL vs RR,RL (bound); θ3 = 0.5 gives FR,RR vs FL,RL (pace). This matches the paper's trot (0.5,0,0), bound (0,0.5,0), pace (0,0,0.5). Note the *code names* ("offset" → bound, "bound" → pace) and the `gaitwise_curricula` labels ("pace" writes cmd 6, "bound" writes cmd 7) are therefore swapped relative to the gait they produce; this is harmless because both are sampled, but anyone copying the label-to-gait mapping should verify with contacts.
- **[inference]** `self.foot_indices` is copied *before* the duration warp, so `feet_clearance_cmd_linear` and `raibert_heuristic` use the raw phase while `clock_inputs` and `desired_contact_states` use the warped phase; with duration fixed at 0.5 the two coincide, so the released policy was never trained with a duty factor ≠ 0.5.
- **[inference]** The code's exponent is r_neg / 0.02 (= 50·r_neg), not 0.02·r_neg as the paper's text states; since every negative scale is small (e.g. −0.04 slip, −30 clearance on squared metres) the effective exponent is still O(1). The contact terms are negative-valued (−(1−C)(1−exp(…))) so, despite the +4.0 scale, they live in the exponent and can at most drive the task reward toward zero—they cannot be "bought off" by velocity reward.
- **[inference]** Because `sin(2πφ)` alone is ambiguous between φ and 0.5−φ, the policy must disambiguate the clock from the contact state/history or the two previous actions; the authors also compute double/half-time sines, suggesting they experimented with richer clock encodings.
- **[inference]** The smoothing width is ~κ = 0.07 of a cycle on each side of each contact switch (~±18 ms at 4 Hz), i.e. a *soft* boundary rather than a dead zone.

### Gaps
- No per-gait maximum speed is reported; no explicit statement that bound/pronk reached a flight phase at speed. The command curriculum goes to 3 m/s but the only quantified high-speed result is a 3 m/s trot during the leap.
- Simulation dt / policy rate are not in the fetched config lines (decimation 4 only).

---

## Q3. Shao et al. 2021/2022, "Learning Free Gait Transition for Quadruped Robots via Phase-Guided Controller" (RA-L 7(2):1230–1237; Black Panther, ~9 kg)

### Takeaway
Each leg carries a Hopf-oscillator phase; gait = (T, β, phase-offset vector) and the gait transition is literally "replacing one coupling matrix with another". The policy observes sin/cos of all four phases, imitates a polynomial foot trajectory through joint-space terms, and gets one phase-guided contact term r_c = exp(−Σ_i F_i sin²φ_i) in which sin²φ_i deliberately zeroes the penalty at the swing/stance boundaries (a designed dead zone). Speeds are low (0.5 m/s transitions); the authors report swing height coming out lower than designed and 50 % longer stance in pace.

### Cited Findings
- Phase: φ_i ∈ [−π, π), decreasing in time; "The stance state of the i-th leg is represented by φ_i∈[0,π) and the swing state by φ_i∈[−π,0)." Step lengths a_i^x = v_x·T·β, a_i^y = (v_y + k_i·ω·l_x/2)·T·β with k_1 = k_2 = 1, k_3 = k_4 = −1. Hopf parameters α = 50, μ = 1, b = 50, δ = 1. — [Shao et al., arXiv 2201.00206 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2201.00206)
- Gait table (Table I): trot T = 0.5 s, β = 0.5, offsets [0, π, π, 0]; pace T = 0.5, β = 0.5, [0, π, 0, π]; bound T = 0.3 s, β = 0.4, [0, 0, π, π]; four-legged walk T = 0.6, β = 0.75, [0, 0.5π, π, 1.5π]; three-legged walk T = 0.45, β = 2/3, [0, 2π/3, 4π/3]. — [Shao et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2201.00206)
- Transition: coupling via 2×2 rotation matrices R_ij built from θ_dij = φ_di − φ_dj; "the gait transition can be realized by simply replacing one matrix with another"; transition offset θ^trans = θ^target + kη(θ^target − θ^init), overshoot k = 0.5, η = remaining progress; a pace-to-trot example takes ~1.0 → 2.48 s. — [Shao et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2201.00206)
- Reference foot trajectory (Eq. 1): r^x = a^x(6p⁵ − 15p⁴ + 10p³ − 0.5); z = 0 in stance and h(−64p⁶ + 192p⁵ − 192p⁴ + 64p³) in swing with h = 8 cm fixed; joints from analytic IK. — [Shao et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2201.00206)
- Policy input (41-D): v_des (3), sin/cos of the four phases (8), joint pos (12), joint vel (12), base angular velocity (3), gravity direction (3). Output: 12 joint targets to PD. LSTM 2×128. — [Shao et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2201.00206)
- Reward (Eq. 7): r = w·[r_τ, r_v, r_j, r_b, r_h, r_c], w = [0.2, 0.15, 0.5, 0.05, 0.05, 0.05]; r_j = 0.25·exp(−2‖Δq_j‖²) + 0.75·exp(−2‖Δq̇_j‖²) (reference imitation); r_τ = 0.5·exp(−‖0.05τ‖²) + 0.5·exp(−‖0.5τ̇‖²); r_v = exp(−8‖Δq̇_b‖²); r_b = exp(−80‖r_g − z‖²); r_h = exp(−80‖q_bz − q_bz^des‖²); **r_c = exp(−Σ_i F_i·sin²φ_i), F_i = c_i‖0.08 f_i‖² + (1 − c_i)‖2 v_i‖²**, c_i = 1 if swing desired, 0 if stance; "The term sin²φ_i is designed to reduce the effect of this penalty at φ_i = 0 and π". No foot-height term. — [Shao et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2201.00206)
- Results: robot ~9 kg; velocity error over 2 s: walk 0.04, trot 0.12, pace 0.15, bound 0.16 m/s; trot→bound at 0.5 m/s: 0.21 m/s velocity error, 0.83 similarity. Limitations: "the actual swing height is generally lower than designed" (torque penalty), pace stance "50% longer than the expectation", bound has larger pitch. No velocity range or per-gait top speed stated. — [Shao et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2201.00206)
- Critique by others: this approach "requires highly tuned foot trajectory polynomials and phase generation functions". — [DeFazio et al., arXiv 2107.10969](https://arxiv.org/html/2107.10969v3)

### Inferences
- **[inference]** r_c is a *multiplicative* exponential of the summed violation (one exp around the sum), so a single foot slamming in swing can zero the term; the sin² gating widens the tolerance around contact switches instead of using smoothed indicators (contrast with Siekmann/WTW CDFs).
- **[inference]** Bound at T = 0.3 s (3.3 Hz) with β = 0.4 on a 9 kg robot is the only sub-0.5 duty-factor gait specified; the paper never claims an aerial phase.

### Gaps
- No trained velocity range, no per-gait maximum speed, no gallop.

---

## Q4. Bellegarda / Shafiee / Ijspeert: CPG-RL (2022), DeepTransition (2023/24), AllGaits (2024)

### Takeaway
In this line the gait is imposed *structurally*, not by reward: the policy outputs oscillator intrinsic amplitude μ and frequency ω (and sometimes a phase/offset), a fixed foot-trajectory map turns (r_i, θ_i) into foot targets, and the gait's phase relationships are fixed by the coupling matrix (w_ij, φ_ij). Rewards are only velocity tracking plus regularisers—"we do not need to specify any 'style' rewards". AllGaits shows all 9 gaits (incl. bound, pronk, canter, transverse and rotary gallop) on a Go1 with a single policy trained at 0.2–3 m/s and switches gaits "at any velocity" by swapping the coupling matrix; DeepTransition lets walk→trot transitions emerge from viability/efficiency and reports Fr = 0.574 at 1.3 m/s.

### Cited Findings — CPG-RL (Unitree A1, hardware)
- Oscillator used (no coupling): r̈_i = a(a/4(μ_i − r_i) − ṙ_i); θ̇_i = ω_i; φ̇_i = ψ_i, a = 150. Foot map: x = −d_step(r_i − 1)cosθ_i cosφ_i; y = −d_step(r_i − 1)cosθ_i sinφ_i; z = −h + g_c sinθ_i if sinθ_i > 0 else −h + g_p sinθ_i (g_c swing clearance, g_p stance penetration). — [CPG-RL, arXiv 2211.00458 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2211.00458)
- Action a = [μ, ω, ψ] ∈ ℝ¹² at 100 Hz, μ ∈ [1,2], ω ∈ [0, 4.5] Hz, ψ ∈ [−1.5, 1.5] Hz. Observation (full): orientation, lin/ang velocity, joint pos/vel, foot contact booleans, last action, CPG states {r, ṙ, θ, θ̇, (φ, φ̇)}, commands; sin/cos encoding not mentioned. — [CPG-RL (ar5iv)](https://ar5iv.labs.arxiv.org/html/2211.00458)
- Reward (weights × dt, dt = 0.01, f(x) = exp(−‖x‖²/0.25)): fwd-vel tracking 0.75, lateral 0.75, yaw 0.5, −v_z² 2, −‖ω_xy‖² 0.05, work −|τ·(q̇^t − q̇^{t−1})| 0.001. No swing-time or contact term. Final design sets w_ij = 0 (no coupling). — [CPG-RL (ar5iv)](https://ar5iv.labs.arxiv.org/html/2211.00458)
- Results: approximate trot at 0.8 m/s with ~0.5 s cycle, swing shorter than stance; hardware 0.3–0.8 m/s with up to 13.75 kg added (115 % of nominal); training range 0.2–1 m/s. Failures: without foot-contact feedback "the agent could not learn to locomote at any fixed velocity"; joint-space PD baselines exploited the simulator. No bound/pronk reported. — [CPG-RL (ar5iv)](https://ar5iv.labs.arxiv.org/html/2211.00458)

### Cited Findings — DeepTransition / "Viability leads to the emergence of gait transitions" (A1 hardware, Go1 sim; Nature Comms 2024)
- Coupled oscillator: θ̇_i = ω_i + Σ_j r_j w_ij sin(θ_j − θ_i − φ_ij); r̈_i = α(α/4(μ_i − r_i) − ṙ_i). Flat terrain: policy modulates μ and ω; walk and trot use fixed coupling matrices with w_ij = 1; ω bounded by a linear function of desired velocity with upper bounds "23 and 60 rad/s for walking and 30 and 70 rad/s for trotting". Gap crossing: a = [μ, ω, x_off] ∈ ℝ¹², μ ∈ [0.5, 4], ω ∈ [0, 40] rad/s, x_off ∈ [−7, 7] cm, 100 Hz, w_ij = 0. — [DeepTransition, arXiv 2306.07419 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2306.07419)
- Reward: viability (velocity tracking), CoT, peak contact force above a 180 N threshold, base orientation; "the low and medium weights are selected to be approximately 1% and 50% of the high values" (numbers in supplementary). Training velocities: walking 0.3–1.0 m/s, trotting 0.9–2.1 m/s; gap crossing 1 m/s command (reached 1.5 m/s). — [DeepTransition (ar5iv)](https://ar5iv.labs.arxiv.org/html/2306.07419)
- Transition data: Table 2 lists Froude number 0.574 at 4.68 km/h (1.3 m/s); gap crossing produced trot→pronk→trot transitions; forcing walk/trot/bound gave 48 %/13 %/25 % success. No bound or gallop emerged. Hardware: four gaps 30/21/18/14 cm at 1.3 m/s. Code: github.com/MiladShafiee/DeepTransition. — [DeepTransition (ar5iv)](https://ar5iv.labs.arxiv.org/html/2306.07419), [GitHub](https://github.com/MiladShafiee/DeepTransition)

### Cited Findings — AllGaits (Unitree Go1, hardware for all 9 gaits per video)
- Same rhythm generator; one oscillator per leg, order FR, FL, HR, HL; coupling matrices Φ built from the contact timings in Fig. 3 for Walk, Amble, Trot, Pace, Bound, Pronk, Canter, Transverse Gallop, Rotary Gallop; w_ij = 10 "enforce the gait". Action a = [μ, ω] ∈ ℝ⁸, μ ∈ [1,2], ω ∈ [0, 8] Hz, 100 Hz. Observation: commands, orientation, body velocities, joint pos/vel, contact booleans, last action, CPG states {r, ṙ, θ, θ̇}; the agent is not told the coupling matrix. — [AllGaits, arXiv 2411.04787](https://arxiv.org/html/2411.04787v1)
- Reward (Table I, f(x) = exp(−‖x‖²/0.25), dt = 0.01): lin-vel tracking 3·dt, lateral/vertical penalty 2·dt, angular-velocity penalty 0.1·dt, power −|τ·q̇| 0.001·dt; "we do not need to specify any 'style' rewards to try to enforce any particular gait." — [AllGaits](https://arxiv.org/html/2411.04787v1)
- Training velocity 0.2–3 m/s (Table II); gait transitions by resampling the coupling matrix during training; at deployment "between any gaits at any velocity" by swapping the matrix without extra policy input. Pronk with a 0.025 foot offset in front of the hip "notable difficulty" above 2 m/s. Pace and amble decrease step frequency at higher speed and increase step length. Randomisation: link masses ±30 %, 0–5 kg added base mass. — [AllGaits](https://arxiv.org/html/2411.04787v1)

### Inferences
- **[inference]** The CPG route gives hard gait guarantees (phase relationships are enforced by w_ij = 10 coupling, not learned) and cheap transitions, at the cost of a hand-designed swing trajectory (g_c, g_p, d_step) and an action space that cannot change the contact schedule except through μ, ω. No paper in this line reports a speed above 3 m/s or a flight-phase bound/gallop speed.
- **[inference]** DeepTransition's Froude 0.574 at 1.3 m/s implies the leg length used was ≈ 0.30 m (1.3²/(9.81·0.574) = 0.300 m), i.e. A1 nominal hip height.

### Gaps
- Numeric reward weights for DeepTransition (supplementary only), per-gait speed limits in AllGaits, and the hardware speeds for bound/gallop in AllGaits are not in the text. Froude numbers are not discussed in AllGaits.

---

## Q5. Other explicit-phase / gait-conditioned quadruped controllers (trot, bound, gallop), with exact rewards

### Takeaway
Three families recur: (a) **clock + von-Mises contact rewards** (Siekmann style): Symmetry-guided hierarchy (Go2; rotary/transverse gallop offsets, duty factor as policy input, temporal-symmetry reward); Latent-space multi-gait (Go1; σ = 0.05 CDF contact probability, force/velocity penalties, 1–4 m/s commands); (b) **phase as hard contact schedule** with a model-based or heuristic foot trajectory (Yang et al. 2021 A1 fly-trot to 2.5 m/s with f ≤ 4 Hz and swing ratio 0.6; Kim 2021 Laikago pace/trot/bound with leg-phase agreement reward w = 300); (c) **gait from contact pattern only, no clock** (Hound 45 kg 6.5 m/s with a diagonal-pair contact reward; S-Cheetah 20 kg 6.9 m/s sim with a Gaussian-kernel phase-offset reward on contact events; Mini Cheetah 3.9 m/s with just foot air-time). The only hardware runs above 4 m/s in this survey use family (c) and no clock.

### Cited Findings
**Symmetry-guided RL hierarchy (Unitree Go2; arXiv 2403.10723)**
- Phase offsets (order LH, LF, RF, RH): trot (0, 0.5, 0, 0.5); bound (0, 0.5, 0.5, 0); half-bound L (0, 0.63, 0.37, 0); half-bound R (0, 0.37, 0.63, 0); rotary gallop (0.13, 0.37, 0.63, 0.87); transverse gallop (0.13, 0.63, 0.37, 0.87). — [arXiv 2403.10723v4](https://arxiv.org/html/2403.10723v4)
- Policy input: sin(2πφ_i) per leg, the offset vector θ, and r = [β, 1−β]; stance occupies [1−β, 1), swing [0, 1−β); indicators smoothed with a von Mises distribution and used as expectations; clearance phase s_i = clip(φ_i/(1−β), 0, 1). Stride period T and duty factor β are fitted functions of normalised command speed with constants a_T = 2.55, b_T = 0.20, c_T = 0.975, a_β = 0.5588, b_β = 0.20, c_β = 0.681, plus a perturbation δ ~ U(−1,1). — [arXiv 2403.10723v4](https://arxiv.org/html/2403.10723v4)
- Reward R = max{0, 1 + R_cmd + R_smooth + R_sym}: x-vel −0.3(1 − exp(−2|v_x − v_x^cmd|)); y-vel −0.3(1 − exp(−10|Δv_y|)); yaw −0.3(1 − exp(−5|Δω|)); base height −0.3(1 − exp(−5 d_h)); torque diff −0.1(1 − exp(−0.1‖τ_t − τ_{t−1}‖₁)); hip smoothness −0.15(1 − exp(−0.5Σ|a_hip|)); swing clearance −0.15·I_swing·(1 − exp(−20 c_foot)); **temporal symmetry R_tem = −0.15·Σ_i (E[I_swing](1 − exp(−0.001‖f_i‖)) + E[I_stance](1 − exp(−2‖v_i‖)))**; morphological symmetry −0.15(1 − exp(−5 d(G_σ))). — [arXiv 2403.10723v4](https://arxiv.org/html/2403.10723v4)
- Training v_x ∈ [−2, 2] m/s; sim tests at ±2 m/s; hardware at 0.8 m/s (kp = 30, kd = 0.65); transitions "within a single step (approximately 0.5 s)"; on hardware bounding/half-bounding contacts deviated ~0.1 s from the desired sequence though paired limbs stayed synchronised; removing morphological symmetry doubled gait-consistency error (0.2 → 0.4) and raised CoT 30–50 %. — [arXiv 2403.10723v4](https://arxiv.org/html/2403.10723v4)

**Learning Multiple Gaits within Latent Space (Unitree Go1 Edu, ~13 kg; arXiv 2308.03014)**
- Four phases φ_i ∈ [0,1): φ_1(t+1) = (φ_1 + f·dt) mod 1, φ_i = (φ_1 + ϕ_i) mod 1, dt = 0.02 s; stance while φ < φ_stance. Offsets (FL reference): walk (0.5, 0.25, 0.75), trot (0.5, 0.5, 0), pace (0.5, 0, 0.5), pronk (0,0,0), bound (0, 0.5, 0.5). Gait vector g_t (8-D) = sin(2πφ_1), cos(2πφ_1), ϕ_2..4, f, φ_stance, target base height. C_des built from Normal CDFs with σ = 0.05. — [arXiv 2308.03014](https://arxiv.org/html/2308.03014v1)
- Rewards: lin-vel exp(−‖Δv‖/0.15) ×1.0; yaw exp(−‖Δω‖/0.15) ×0.5; torque 1e−4; joint acc 2.5e−7; action change 0.1; base height 1.0; collision 0.1; style (CAMP) 0.5; **contact ×1.0: −Σ C_des·[1 − exp(−‖v_foot,xy‖/1.25)] − Σ (1 − C_des)·[1 − exp(−‖f‖/50)]**; no foot-height term. — [arXiv 2308.03014](https://arxiv.org/html/2308.03014v1)
- Sim speed ramp 1 → 4 m/s: walk/trot/pace ≈ 0.1–0.5 m/s RMSE; bound and pronk ≈ 1.1–1.5 m/s RMSE with large variance; common gaits (pace, pronk, bound) 0 % on ≥5 cm stairs and ≥30° slopes; outdoor agile test at 2.5 m/s. — [arXiv 2308.03014](https://arxiv.org/html/2308.03014v1)

**Yang et al. 2021, "Fast and Efficient Locomotion via Learned Gait Transitions" (Unitree A1, m = 15 kg in the CoT term)**
- Phase integrator per leg (Δt = 0.002 s); high-level policy outputs stepping frequency f (≤ 4 Hz), swing ratio p_swing ∈ (0,1), offsets θ2–θ4 relative to FR; leg swings while phase < 2π·p_swing; swing = quadratic through lift-off, fixed-clearance apex, Raibert landing (reference + ½·stance duration·CoM velocity); stance = convex MPC (Di Carlo 2018), swing legs constrained to zero vertical force. Reward r = 3 − 1·‖(v̄ − v)/v̄‖² − 0.37·CoT, CoT = Σ_12 max(τω + 0.3τ², 0)/(m g v̄). Desired speed ramps 0 → 2.5 m/s at 1 m/s². — [arXiv 2104.04644 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2104.04644)
- Hand-tuned references: walk 2 Hz/0.3 swing ratio; slow trot 2 Hz/0.5; rapid trot 4 Hz/0.5; fly-trot 4 Hz/0.6. Learned switching: walk < ~0.9 m/s, trot 0.9–1.8, fly-trot ≥ 1.8 m/s (CoT analysis says 0.8 / 2.0). Hardware ~2.5 m/s (~5 body lengths/s). Gallop was not discovered; a reproduced gallop was ~30 % less efficient than fly-trot. End-to-end baseline "only learned to stand"; PMTG baseline used three legs. — [arXiv 2104.04644 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2104.04644)

**Kim, Son, Lee 2021, hierarchical multi-gait (Laikago in RaiSim, 8 DoF; arXiv 2112.04741)**
- High level: π_high(v) = [B, C_0..C_3], CPG_i(t) = sin(Bt + C_i); in practice C_i fixed by hand and only period B learned; offsets (FR, FL, RR, RL): trot [π, 0, 0, π], pace [π, 0, π, 0], bound [π, π, 0, 0]. Low level outputs thigh scale A and four calf targets. — [arXiv 2112.04741 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2112.04741)
- Cost weights: base ang-vel 120, base lin-vel 500, torque 0.5, joint speed 0.02, foot vertical velocity 1.0, **foot clearance 1.5e4** (shortfall below 0.07 m, scaled by tangential speed, feet with g_i = 0), foot slip 200 (g_i = 1), orientation 100, smoothness 0.5, **leg phase 300: ¼Σ[g_i G_i + (1 − g_i)(1 − G_i)]** (agreement of measured contact g_i with commanded phase G_i); cost scale k_c from 0.3 → 1 via k_{c,j+1} = k_c^{0.999}. — [arXiv 2112.04741 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2112.04741)
- Multi-gait schedule: trot 0–0.5, pace 0.5–1, bound 1–1.5 m/s; "Bound gait showed incomplete result due to contact with the environment"; transitions caused high tracking error from "abrupt change of CPG signal". — [arXiv 2112.04741 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2112.04741), [GitHub](https://github.com/awesomericky/multiple-gait-controller-for-quadruped-robot)

**DeFazio et al., "Learning Quadruped Locomotion Policies using Logical Rules" (A1; arXiv 2107.10969)**
- Gaits as reward machines over contact propositions; frequency = minimum env steps before an RM transition, [6,12] steps for trot/bound/pace/three-one/half-bound and [5,10] for walk; policy sees one-hot RM state u and steps-since-transition ϕ (no sine clock). Rewards: lin-vel exp(−‖c_x − v_x‖²/0.25) ×1; v_z² −2; ‖ω_xy‖² −0.05; yaw 0.5; torque −2e−4; joint acc −2.5e−7; feet air time Σ(t_air − 0.5) ×1; action rate −0.01; RM transition bonus b = 1000. No force/velocity/height terms. Commands [−1,1] m/s; all six gaits transferred to hardware. — [arXiv 2107.10969v3](https://arxiv.org/html/2107.10969v3)

**Learning Emergent Gaits with Decentralized Phase Oscillators (MIT Mini Cheetah, sim; arXiv 2402.08662)**
- Per-leg Tegotae oscillator φ̇_i = 2π(ω − σ·F_i^GRF·(cos φ_i + ξ)); (ω, σ, ξ) = [1, 4, 1] for |v_x| ≤ 0.5, else [min{1.5 + |v_x|, 4}, 1, 0] (ω in cycles/s, so up to 4 Hz at ~2.5 m/s); policy sees sin φ_i, cos φ_i; **gait reward r_gait = −F_i^GRF·sin φ_i** (GRF normalised by mass, clipped to [0,1]); no clearance term. — [arXiv 2402.08662 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2402.08662)
- Ablations: without phase observations or without phase rewards, policies "settle into 2- or 3-legged gaits, with feet dragging or kept in the air"; observations + rewards but no coupling: the policy tracks whatever offsets the oscillators start with and does not converge to a gait; full system converges to trot (plus pronk or bound per figure captions) within ~10 s at σ = 1; with σ = 0 at test the policy "tracks the initial phases and cannot converge to any gait". Disturbance at 3 m/s: failure 7.4 ± 4.0 % (full) vs 25.0 ± 13.5 % (none); "reward signals affected stability more than observations did". — [arXiv 2402.08662 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2402.08662)

**STL gait-aware locomotion (sim-only, leg length 0.41 m; arXiv 2607.00442)**
- Features from contact edges: stride period T, duty factor DF, diagonal phase error e_diag, diagonal 2-contact fraction p_diag2, flight fraction p_flight. Bound spec: p_flight ≥ 0.04, p_front ≥ 0.18, p_hind ≥ 0.16, p_all4 ∈ [0.10, 0.30], p_diag2 ≤ 0.03; trot spec e_diag ≤ 0.11, diagonal purity ≥ 0.99, 2-contact fraction ≥ 0.70. Mode thresholds walk→trot 0.72 m/s (exit 0.65), trot→bound 1.75 m/s (exit 1.45). Reward r = w_safe·tanh(μ_safety) + w_track·tanh(μ_track) + w_pattern·tanh(μ_pattern) − 1e−6·J_τ, weights (1.0, 1.0, 1.1) for walk/trot and (1.0, 1.15, 1.3) for bound; no clock in the observation (15-step history instead). Training 0–1.9 m/s, evaluation to 2.1 m/s; the heuristic baseline "continues to execute a trot-like gait" at high speed and fails at 2.0–2.1 m/s. — [arXiv 2607.00442v1](https://arxiv.org/html/2607.00442v1)

**S-Cheetah (20 kg, 0.58 m leg, sim-only; arXiv 2605.27909)**
- Rotary-gallop reward specifies only the ipsilateral lead/trail offset: r_pair = exp(−Δδ²/σ²) with Δδ the shortest phase distance between the measured offset (from ground-contact events) and target δ*, r_gait = r_front · r_rear; setting δ* = 0 "is meant to prevent bounding". Peak 6.9 m/s (Isaac Sim) and 6.0 m/s (MuJoCo) vs 6.0/4.8 for a rigid trunk. No σ, δ*, stride frequency or duty factor reported; no hardware. — [arXiv 2605.27909](https://arxiv.org/html/2605.27909)

**Actuator-constrained RL (KAIST Hound, 45 kg; arXiv 2312.17507)**
- No clock; the gait reward (weight 1.2) is paid when RR+FL are in contact while RL+FR are not, or the reverse (diagonal pairing). Other weights: lin-vel 6.0, ang-vel 3.0, contact velocity −6.0, slip −0.16, orientation −3.0, torque −2e−4, joint pos −0.75, joint speed −3e−4, joint acc −0.67e−2, base motion −4, smoothness −2.5/−0.8. Curriculum U(−0.3, 1.5) → U(−1.4, 7.0) m/s; 6.5 m/s on a treadmill (7 m/s attempt failed, robot pushed back), 5.9 m/s outdoors; cycle 0.25 s (~4 Hz); PD kp = 50, kd = 1.0; without the motor-operating-region constraint the policy fell at 5 m/s. — [arXiv 2312.17507v1](https://arxiv.org/html/2312.17507v1)

**Rapid Locomotion via RL (MIT Mini Cheetah, 9 kg; arXiv 2205.02824)**
- No clock, phase or contact schedule; reward: xy-vel 0.02, yaw 0.01, v_z² −0.04, roll-pitch vel −0.001, base height −0.6, orientation −0.002, self-collision −0.02, joint limits −0.2, torque −2e−7, joint acc −5e−9, action rate −2e−4, **foot airtime Σ t_air·1(new contact) 0.02**. Curriculum from v_x ∈ [−1,1]; 3.9 m/s sustained on hardware; without curriculum the robot "jitter[s] in place"; without online system ID 2.49 m/s instead of 3.81 m/s at a 6 m/s command. Gait type at top speed not reported. — [arXiv 2205.02824 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2205.02824)

**Fu et al. 2021, "Minimizing Energy Consumption Leads to the Emergence of Gaits" (Unitree A1)**
- Energy reward only: walk at 0.375 m/s, trot at 0.9 m/s, and at 1.5 m/s "bouncing with approximately half the gait cycle as flight phase"; trot Froude numbers A1 0.316 vs sheep 0.30, horses 0.61, dogs 0.50. — [arXiv 2111.01674](https://arxiv.org/pdf/2111.01674)

**Humphreys & Zhou 2025, bio-inspired gait strategies (Unitree A1; arXiv 2412.09440)**
- Gait set: stand, trot, run, bound, pronk, limp, amble, hop (no gallop); scheduler outputs reference contacts c^ref ∈ 𝔹⁴ and Raibert foot references; locomotion reward r_L = −1.5·r_η + 15·r_vcmd − 10·r_f − 5·r_stab with r_f = |c^err| + Σ‖p_i − p_i^ref‖² (contact error + foot placement); stability term Ω_stab = g/(h f²) (inverse Froude-like) and transition length C = e^{−2Ω}; hardware max speeds 1–2 m/s. — [arXiv 2412.09440](https://arxiv.org/html/2412.09440)

**Yang et al. 2020, MELA (Jueying)** — trotting, steering and fall recovery via gated experts; nothing in the retrieved text imposes a gait by phase. — [arXiv 2012.05810](https://arxiv.org/abs/2012.05810)

### Inferences
- **[inference]** The quadruped "force in swing / velocity in stance" pair is used with three different smoothers: Normal CDF (κ = 0.07 WTW, σ = 0.05 latent-space), von Mises expectation (symmetry-guided), or sin² gating (Shao). The force scale is 50–100 N²-ish (σ_f = 100 in WTW; 1/50 N in latent-space; 0.001/N in symmetry-guided), velocity scale 1–10 (σ_v = 10 m²/s² WTW; 1/1.25 latent; 2/‖v‖ symmetry-guided).
- **[inference]** Every hardware demonstration at ≥ 3.9 m/s in this survey (Mini Cheetah 3.9, Hound 6.5, wheeled ANYmal 5.0 in Q8) used *no* clock; the clock-conditioned works top out at ≤ 3 m/s commanded (WTW, AllGaits, latent-space 2.5 m/s outdoors). This is correlation, not proof that clocks block speed.

### Gaps
- No source reports a clock-conditioned (Siekmann/WTW-style) quadruped bound or gallop with a measured flight phase above ~2.5 m/s on hardware. S-Cheetah's 6.9 m/s gallop is sim-only and its σ/δ* are unpublished.
- "Learning Agile Locomotion via Adversarial Imitation", DreamWaQ and HIM were not retrieved; to my knowledge they do not impose gaits via phase (unverified—treat as gap).

---

## Q6. What breaks: policies ignoring the clock, phase-locking failures, dead zones, the need for dense kinematic terms, exploration

### Takeaway
Documented failures cluster into: (1) **non-Markov reward without a clock input** → shuffling or 2-/3-legged gaits; (2) **gait fusion / asymmetric collapse** when offsets and ratios are both randomised (Siekmann) or when the phase reward is weak relative to effort terms (Shao's swing height collapses, pace stance 50 % too long); (3) **velocity-scaled or phase-gated clearance terms that can be satisfied by barely moving** (Solo12 / hierarchical adaptation); (4) **fixed cadence** hurting rough terrain (bipeds); (5) transitions with abrupt phase jumps (Kim) and hardware contact timing drifting ~0.1 s in bound (symmetry-guided).

### Cited Findings
- Disney bipedal character ablation: with joint-tracking and contact weights zeroed and the phase signal removed, "the result is a policy that rapidly shuffles the feet"; adding the phase input and contact reward back, "the resulting policy follows the stepping pattern well"; the phase signal and kinematic reference "contain the same information". — [arXiv 2501.05204](https://arxiv.org/pdf/2501.05204)
- Decentralised-oscillator ablation (Mini Cheetah): without phase observations or without phase rewards the policies end in 2-/3-legged gaits with feet dragging or held in the air; the no-reward case is "non-Markov because they get inconsistent rewards for the same observable state". — [arXiv 2402.08662 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2402.08662)
- Siekmann: varying both offsets and ratios led to "asymmetrically walking instead of hopping" or a "fusion of all the different commanded gaits"; stutter instead of two-foot hops required a hop-symmetry term. — [arXiv 2011.01387 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2011.01387)
- Shao: "the actual swing height is generally lower than designed" because torque is penalised; pace stance 50 % longer than commanded. — [arXiv 2201.00206 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2201.00206)
- Walk These Ways: pacing and bounding emerge later in training than trotting and pronking; the gait-conditioned policy tracks velocity slightly worse than the gait-free baseline. — [arXiv 2212.03238 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2212.03238)
- Dead-zone-like clearance failures: Solo12 uses Ji et al.'s clearance term "scaled by the velocity of the foot in the x, y direction so that the target is not active during the ground contact", target 6 cm; the hierarchical-adaptation paper observed "foot height is lower than the target because the foot clearance reward does not only depend on p_max". — [Solo12, Sci. Reports 2023](https://www.nature.com/articles/s41598-023-38259-7), [Hierarchical scheme (ResearchGate)](https://www.researchgate.net/publication/376658407_A_Hierarchical_Scheme_for_Adapting_Learned_Quadruped_Locomotion)
- Deliberate dead zone: Shao's sin²φ_i gating "reduce[s] the effect of this penalty at φ_i = 0 and π when the desired contact state changes". — [arXiv 2201.00206 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2201.00206)
- Hard-threshold alternative (MPC-Injection, Table 8/9): φ = (t/0.52) mod 1, S_i(φ) = 1[((φ + δ_i) mod 1) < 0.52], δ_FR = δ_RL = 0, δ_FL = δ_RR = 0.5, plus a bad-two-foot-contact penalty and a clearance penalty with z_tar = 0.07. — [arXiv 2606.26392](https://arxiv.org/pdf/2606.26392)
- Phase-gated clearance (Miki et al.): "when a leg is in swing phase, i.e., φ_i ∈ [0, π), the robot should lift the corresponding foot higher than its surroundings", with a penalty to prevent unnecessarily high clearance. — [arXiv 2201.08117](https://arxiv.org/pdf/2201.08117)
- Fixed cadence as the failure: "this periodic reward function produces good quality gaits on flat terrain, however performance on rough terrain is less satisfactory ... due to the fixed cadence embedded in the gait clocks"; a humanoid follow-up lets the policy "control the clock signal by predicting scalar offsets to the phase variable", noting that for bipeds this "was found to have negligible impact". — [arXiv 2304.07236](https://arxiv.org/pdf/2304.07236), [arXiv 2504.13619](https://arxiv.org/pdf/2504.13619)
- Transition failures: Kim et al. attribute high tracking error to "abrupt change of CPG signal which corresponds to abrupt change of gait"; bound "incomplete ... due to contact with the environment". — [arXiv 2112.04741 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2112.04741)
- Hardware phase drift: in bounding/half-bounding on Go2, contacts deviated ~0.1 s from the desired sequence while paired limbs stayed synchronised. — [arXiv 2403.10723v4](https://arxiv.org/html/2403.10723v4)
- Speed-related: Hound notes "Contact probability estimates are noisy at high speed, which complicates contact-based rewards"; Rapid Locomotion: no curriculum → the robot "jitter[s] in place". — [arXiv 2312.17507v1](https://arxiv.org/html/2312.17507v1), [arXiv 2205.02824 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2205.02824)
- Practical weighting: an Isaac-Sim-to-real quadruped paper sets "large weights ... to the feet clearance reward and the foot airtime reward" to make the policy lift its feet. — [arXiv 2607.18135](https://arxiv.org/pdf/2607.18135)

### Inferences
- **[inference]** "Policy ignores the clock" is a reward-design symptom: it occurs when a phase-independent behaviour (shuffle, 3-legged hop, stand) scores nearly as well as the phased one. The documented cures are (i) make the phase term unavoidable (WTW puts it in the exponent; Shao/Hound/Kim use large weights 300–1.5e4 relative to effort), (ii) add a phase-indexed kinematic target (WTW clearance −30 with a triangular phase profile; Kim 0.07 m target), (iii) couple oscillators (σ = 1 in the decentralised paper) so the clock itself resists drifting.
- **[inference]** Nobody reports exploration-noise scale as a cause; this remains undocumented.

### Gaps
- No quantitative study of phase-locking failure rates or of exploration-noise effects on clock following was found.

---

## Q7. Frequency / duty ranges vs. robot size and speed (Froude scaling); typical values for 10–30 kg at 3–6 m/s

### Takeaway
Published RL quadrupeds use stepping frequencies of 2–4 Hz (Go1/A1, 12–15 kg) and ~4 Hz at 6.5 m/s on a 45 kg Hound; swing ratios rise from 0.3 (walk) to 0.5 (trot) to 0.6 (fly-trot). Froude numbers: robots trot at Fr ≈ 0.3–1.3, MIT Cheetah I transitioned trot→gallop at Fr ≈ 2.1 (3.2 m/s), and 6 m/s on MIT Cheetah corresponds to Fr ≈ 7.3. For a 0.3 m leg, 3–6 m/s is Fr ≈ 3–12—well into the animal/robot gallop regime.

### Cited Findings
- Fr = v²/(g·l), l = leg length; Owaki & Ishiguro's CPG robot went walk→trot→gallop with speed and found trot and gallop the most efficient in their Froude ranges, canter less efficient than trot. — [Owaki & Ishiguro, Sci. Reports 2017](https://www.nature.com/articles/s41598-017-00348-9)
- MIT Cheetah I trot-to-gallop transition and gallop at 3.2 m/s (Fr = 2.1) on a treadmill; the MIT Cheetah controller ran to 6 m/s (Fr ≈ 7.34); speed-optimal walking frequency ≈ 3.4 Hz and trotting ≈ 4 Hz. — [MIT Cheetah I (ResearchGate)](https://www.researchgate.net/publication/304070299_Implementation_of_trot-to-gallop_transition_and_subsequent_gallop_on_the_MIT_Cheetah_I)
- Cheetah-cub: running trot with short flight phases at Fr = 1.30 (1.24 m/s, cycle frequency 3.5 Hz); frequency and hip amplitude increased linearly with speed in optimisation. — [Cheetah-cub (ResearchGate)](https://www.researchgate.net/publication/256483927_Towards_Dynamic_Trot_Gait_Locomotion_Design_Control_and_Experiments_with_Cheetah-cub_a_Compliant_Quadruped_Robot)
- A1 (energy-emergent gaits): trot Fr 0.316 at ~0.9 m/s; bouncing with half-cycle flight at 1.5 m/s. — [arXiv 2111.01674](https://arxiv.org/pdf/2111.01674)
- DeepTransition: Fr 0.574 at 1.3 m/s (A1). — [arXiv 2306.07419 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2306.07419)
- Dogs: walking Fr [0.10, 0.40), gait/canter [0.40, 4.00]; animal trot includes a flight phase at higher speed. — [arXiv 1902.07346](https://arxiv.org/pdf/1902.07346)
- Humans walk→run at Fr ≈ 0.5; trot→gallop transition speed correlates with body mass across quadrupeds. — [Wikipedia summary of Alexander / Hoyt-Taylor](https://en.wikipedia.org/wiki/Transition_from_walking_to_running)
- Frequency ranges used in RL: WTW 1.5–4 Hz (paper) / 2–4 Hz (train.py) on Go1; CPG-RL ω ∈ [0, 4.5] Hz on A1; AllGaits ω ∈ [0, 8] Hz on Go1 at 0.2–3 m/s; Yang 2021 f ≤ 4 Hz with swing ratio 0.3/0.5/0.6 for walk/trot/fly-trot on A1 to 2.5 m/s; decentralised oscillators ω → 4 Hz at ~2.5–3 m/s on Mini Cheetah; Hound (45 kg) 0.25 s cycle (4 Hz) at 6.5 m/s; Shao bound T = 0.3 s (3.3 Hz), β = 0.4 on a 9 kg robot. — sources as cited in Q2, Q4, Q5
- Symmetry-guided Go2: T and β decrease with normalised speed via fitted constants (a_T = 2.55, b_T = 0.20, c_T = 0.975; a_β = 0.5588, b_β = 0.20, c_β = 0.681). — [arXiv 2403.10723v4](https://arxiv.org/html/2403.10723v4)

### Inferences
- **[inference, computed]** For the user's robot with l ≈ 0.30 m (0.39 m if the wheel radius is added to the leg): Fr(3 m/s) = 3.1 (2.4), Fr(4 m/s) = 5.4 (4.2), Fr(5 m/s) = 8.5 (6.6), Fr(6 m/s) = 12.2 (9.5). Every published robot that ran at Fr > 2 (MIT Cheetah I/II, Hound, Mini Cheetah ≥ 3.9 m/s) used a gallop/bound or a trot with flight, so a duty factor < 0.5 and an aerial phase should be expected to be *necessary* above ~3 m/s, not optional.
- **[inference]** Stride frequency saturates around 4 Hz across 9–45 kg robots, so speed above ~3 m/s comes from stride length (flight) rather than cadence; for a WTW-style command space this means allowing duty ≈ 0.3–0.45 and frequency 3–4.5 Hz rather than extending frequency.

### Gaps
- No source gives a fitted f(v) or β(v) law for a 20–30 kg RL quadruped at 3–6 m/s; the only ≥ 5 m/s hardware data is the 45 kg Hound (4 Hz, duty not stated).

---

## Q8. Transfer to a 22.9 kg wheeled quadruped (0.3 m legs, 0.086 m wheels) that rolls during stance

### Takeaway
Mechanisms that act on *contact state* (swing-force penalties, contact-pattern rewards, leg-phase agreement, von-Mises desired-contact probabilities, flight-fraction specs) transfer unchanged. Mechanisms that act on *stance foot velocity* or *foot placement relative to the hip* (Siekmann/WTW stance-velocity term, Raibert heuristic, CPG foot-trajectory sweeps, Kim's slip cost) assume a stationary foot and a leg that sweeps backward during stance; on a rolling wheel they either must be re-expressed at the contact point (hub velocity minus ω_wheel × r) or dropped. The only hardware RL wheeled-legged systems found (ANYmal-on-wheels, 5.0 m/s) deliberately removed CPG/gait priors and let stepping emerge.

### Cited Findings
- ANYmal wheels (Lee et al.): no gait clock; the CPG was dropped from the action space "to remove any engineered bias in the motion"; gait switching "is learned without handcrafted heuristics like CPG or predefined gait sequences"; mostly drives on flat ground, "trotted like a normal point-foot quadruped" on stairs and steep hills, asymmetric creeping+driving on large obstacles; stepping on slopes emerged only on steep slopes above 0.5 m/s; peak 5.0 m/s on flat terrain (hardware limit 6.2–6.3 m/s). — [arXiv 2405.01792v1](https://arxiv.org/html/2405.01792v1)
- Transformable quadruped wheelchair: same reward for walking and wheeled modes except "r_feet_air_time and r_undesired_contacts were disabled in wheeled mode". — [PMC12846294](https://pmc.ncbi.nlm.nih.gov/articles/PMC12846294/)
- WTW stance term penalises the 3-D norm of the foot-body velocity whenever C_i ≈ 1 (`_reward_tracking_contacts_shaped_vel`), and the Raibert term targets a foot x-offset of ±0.5·v_x/(2f) around the hip over the cycle. — [corl_rewards.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py)
- CPG-RL and AllGaits prescribe a stance sweep x_foot = −d_step(r_i − 1)cosθ_i and a vertical sinθ_i profile. — [CPG-RL (ar5iv)](https://ar5iv.labs.arxiv.org/html/2211.00458), [AllGaits](https://arxiv.org/html/2411.04787v1)
- Contact-only gait terms: Hound diagonal-pair contact reward; Kim leg-phase agreement ¼Σ[g_i G_i + (1 − g_i)(1 − G_i)]; decentralised r_gait = −F·sin φ; STL p_flight / pair-fraction specs. — [arXiv 2312.17507v1](https://arxiv.org/html/2312.17507v1), [arXiv 2112.04741 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2112.04741), [arXiv 2402.08662 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2402.08662), [arXiv 2607.00442v1](https://arxiv.org/html/2607.00442v1)

### Inferences
- **[inference]** Transfers directly: WTW `tracking_contacts_shaped_force` (swing force), the κ = 0.07 CDF desired-contact window, duty-factor warp, per-leg sine clocks, `feet_clearance_cmd_linear` with the 0.02 m foot-radius offset replaced by the 0.086 m wheel radius, Hound/Kim/STL contact-pattern terms, S-Cheetah's contact-event phase-offset kernel for gallop.
- **[inference]** Must be modified: WTW `tracking_contacts_shaped_vel` and Shao's stance ‖2 v_i‖² should use the wheel *contact-point* velocity (v_hub − ω_wheel × r_wheel, i.e. slip), otherwise the term penalises rolling and pushes the policy toward locked wheels; the Raibert term should either be removed or have its phase-dependent offset zeroed (rolling lets the hub stay under the hip), keeping only the stance-width/length nominal; `feet_slip` must likewise be a slip-velocity, not a hub-velocity, term.
- **[inference]** Will not transfer without redesign: CPG foot-trajectory generators (CPG-RL, AllGaits, Shao polynomial) because they hard-code a backward stance sweep; with wheels the stance "sweep" is produced by wheel torque, so the oscillator would have to drive wheel speed instead of foot x.
- **[inference]** Because the wheels alone top out at ~3.9 m/s and the robot's Fr at 4–6 m/s is 4–12, going faster requires an aerial phase (bound or gallop, duty ≲ 0.4); the clock-conditioned literature has not demonstrated this on hardware above ~2.5 m/s, whereas contact-pattern-only rewards without a clock have (Hound 6.5 m/s, 45 kg). A hybrid—clock-conditioned contact schedule for the gait identity, contact-only (no stance-velocity) shaping, and wheel torque free in stance—has no published precedent found here.

### Gaps
- No RL work was found that combines a gait clock with rolling-stance wheels; the wheeled ANYmal reward table (supplementary) and its mass were not in the fetched text.
