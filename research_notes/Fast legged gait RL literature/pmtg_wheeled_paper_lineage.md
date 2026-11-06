# PMTG-family RL locomotion controllers: the wheeled-quadruped paper (arXiv 2601.10723) and its lineage

Scope: implementation-level description of "policy modulating trajectory generator" (PMTG) controllers, anchored on Yang et al. 2026 ("Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware Nominal Gait Selection", arXiv 2601.10723) and its public MuJoCo sim-to-sim repository (github.com/xu-yang16/wheeled-quadruped-sim2sim, default branch `master`, last push 2024-11-02), plus Iscen 2018, Lee 2020, arXiv 2506.20036 and arXiv 2109.06409.

Conventions used below: "[paper]" = statement in the arXiv text; "[repo]" = statement read verbatim from the repository source files; "(inferred)" = my derivation, not stated by any source. Sources are inline links.

Repository files read verbatim (raw at `https://raw.githubusercontent.com/xu-yang16/wheeled-quadruped-sim2sim/master/<path>`): `sim/policy_manager/PMTG.py`, `sim/policy_manager/policy.py`, `sim/policy_manager/policy_config/my_legged_robot_config.py`, `main.py`, `config/wheeled_legged.yaml`, `sim/command_manager/automaic_command_generator.py`, `sim/state_manager/state.py`, `sim/envs/legged_env.py` (grep only), `resources/wheeled_go1/meshes/wheeled_go1.urdf`, `resources/wheeled_go1/xml/wheeled_go1.xml`, `readme.md`.

---

## Key question 1 — How is the swing trajectory parameterised, and how is stance handled for a wheel that keeps rolling?

### Takeaway
The wheeled paper's trajectory generator is a per-leg phase clock in [0,1) with a swing fraction `DF_swing`; during swing the foot z follows two cubic Hermite segments (lift-off `-16ψ³+12ψ²`, touch-down `16ψ³-36ψ²+24ψ-4`) scaled by step height `h_s`, and in the repo x also follows `-0.05·sin(2πψ)`. In stance the foot is held fixed at `(0, 0, -h_b)` in the horizontal hip frame (no stance sweep), because the wheel rolls: a nominal wheel velocity derived from the commanded twist (paper) or a policy-output wheel velocity (repo) provides the propulsion. The Hermite shape is exactly Lee 2020's FTG with `k = 2ψ` (inferred, verified algebraically).

### Cited Findings

**Paper (arXiv 2601.10723), Section III-A "Augmented Nominal Gait Design":**
- Phase per leg: "φ_{1,2,3,4}^t ∈ [0,1), which updates dynamically based on gait frequency f and control time step dt: φ_i^{t+1} = (φ_i^t + f·dt) (mod 1), i = 1,2,3,4" (Eq. 1) — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Duty factor definition: "each leg's periodical movement is defined by the duty factor DF_swing ∈ [0,1], representing the proportion of swing phase within the full gait cycle. During the stance phase (φ_i^t ∈ [DF_swing, 1)), the wheel's position remains fixed relative to the hip link frame, determined solely by body height h_b." — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Swing curve (Eq. 2), with "normalized swing progress ψ ≜ φ_t / DF_swing (ranging from 0 to 1)": "F(ψ) = -h_b + h_s(-16ψ³ + 12ψ²) for ψ ∈ [0,0.5]; -h_b + h_s(16ψ³ - 36ψ² + 24ψ - 4) for ψ ∈ [0.5,1]", described as "lift-off and touch-down cubic Hermite segments" — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Nominal wheel velocity in stance (Eq. 3): "v_{n,FR}^{wheel} = -(v_x^{cmd} - d_{FR}^{base} ω^{cmd}) / R_wheel, where d_FR^base represents the distance from the base to the FR wheel along the robot's y axis and R_wheel is the wheel radius. Without ground contact, wheel velocity is preserved from the previous moment to conserve energy. The nominal velocities for the remaining wheels are calculated in a similar way." — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Nominal gait Table I: Driving φ=[0,0,0,0], DF_swing=0, f=0; Trotting φ=[0,0.5,0,0.5], DF_swing=0.4, f=1.2; Walking φ=[0,0.25,0.5,0.75], DF_swing=0.225, f=0.8 — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- The paper does not describe any horizontal (x/y) swing sweep; only the z-curve F(ψ) is given — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)

**Repository (`sim/policy_manager/PMTG.py`, header "Copyright (c) 2023, HUAWEI TECHNOLOGIES... BSD-3-Clause"):**
- Gait constants: `_TROT_PHASE_OFFSET = [0, 0.5, 0.5, 0]`, `_TROT_DUTY = 0.4`, `_TROT_F = 1.2`; `_WALK_PHASE_OFFSET = [0, 0.25, 0.5, 0.75]`, `_WALK_DUTY = 0.225`, `_WALK_F = 0.8`; `_DRIVING_PHASE_OFFSET = [0,0,0,0]`, `_DRIVING_DUTY = 0.0`, `_DRIVING_F = 0.5` — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Leg order in the repo is "FR, FL, RR, RL" (comment on `l_hip_sign = [-1, 1, -1, 1]`), so trot offsets [0, 0.5, 0.5, 0] pair FR with RL and FL with RR (diagonal pairs); the paper's Table I writes [0, 0.5, 0, 0.5] in an unstated leg order — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Phase is computed from wall/sim time, with the policy's Δφ added as an offset, not integrated: `self.phi = (self.initial_phase + self.base_frequency_tensor * self.time_since_reset + delta_phi) % 1` — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Lift functions: `"cubic_up": lambda x: -16 * x**3 + 12 * x**2`; `"cubic_down": lambda x: 16 * x**3 - 36 * x**2 + 24 * x - 4`; also available but unused in the config: `"linear_down": 2.0 - 2.0*x`, `"sin": sin(πx)` — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Swing/stance and foot trajectory (`gen_foot_trajectory_axis_z`): `k3 = self.phi < self.duty_factor_tensor; self.is_swing = k3; self.swing_phi = self.phi / self.duty_factor  # [0,1)`; `factor = where(swing_phi < 0.5, f_up(swing_phi), f_down(swing_phi))`; `foot_trajectory[:,:,2] = factor * (is_swing * max_clearance) - body_height`; `foot_trajectory[:,:,0] = -max_horizontal_offset * sin(swing_phi * 2π) * is_swing` — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Driving gait branch: `foot_trajectory[:,:,2] = -body_height; foot_trajectory[:,:,0] = -max_horizontal_offset` (foot held 5 cm behind the hip, all legs in stance) — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Config values: `max_clearance = 0.1`, `body_height = 0.2`, `z_updown_height_func = ["cubic_up", "cubic_down"]`, `max_horizontal_offset = 0.05`, `gait_type = "trot"  # hybrid: [trot, walk, driving]` — [my_legged_robot_config.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py)
- Residuals enter in the "horizontal hip frame": `foot_target_position_in_hip_frame = residual_xyz.reshape(-1,4,3); ... += self.foot_trajectory` — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Horizontal-frame → base-frame transform zeroes yaw and rotates by roll and pitch: `rpy = get_euler_xyz(quaternion); rpy[:,2] = 0; R = Rx(roll)·Ry(pitch); rotated = R·position + hip_position` with `HIP_POSITION = [[0.203,-0.142,0],[0.203,0.142,0],[-0.156,-0.142,0],[-0.156,0.142,0]]` — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- IK: `foot_position = target_position_in_base_frame - hip_offsets` with `HIP_OFFSETS = [[0.1881,-0.04675,0],[0.1881,0.04675,0],[-0.1881,-0.04675,0],[-0.1881,0.04675,0]]`, then the closed-form 3-DoF leg IK: `theta_knee = -arccos(clip((x²+y²+z²-l_hip²-l_low²-l_up²)/(2 l_low l_up), -1, 1))`; `l = sqrt(l_up²+l_low²+2 l_up l_low cos(theta_knee))`; `theta_hip = arcsin(clip(-x/l,-1,1)) - theta_knee/2`; `theta_ab = atan2(l cos(theta_hip+theta_knee/2) y + l_hip z, l_hip y - l cos(theta_hip+theta_knee/2) z)`; output order per leg (abduction, hip, knee) — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Leg geometry constants: `UPPER_LEG_LENGTH, LOWER_LEG_LENGTH, HIP_LENGTH = 0.213, 0.213, 0.08` — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Wheels in the repo are velocity-controlled from the policy output with no nominal term: `wheel_vel = policy_outputs_torch[:, 16:20] * self.cfg.control.wheel_action_scale` (5.0), clipped to `±clip_wheel_actions` (40.0); motor command `target_pos[12:] = 0.0; target_vel[12:] = wheel_actions`; wheel gains `wheel_kp_kd -> (0, 2.0)` — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)

**Lee 2020 FTG (for comparison):**
- "k = 2(φ_i − π)/π, with h = 0.2 m as the maximum foot height"; "k ∈ [0,1]: F(φ_i) = (h(−2k³ + 3k²) − 0.5)·^{Hi}z; k ∈ [1,2]: F(φ_i) = (h(2k³ − 9k² + 12k − 4) − 0.5)·^{Hi}z; otherwise −0.5·^{Hi}z"; "Each swing segment is a cubic Hermite spline with zero first derivative at the joints" — [ar5iv 2010.11251](https://ar5iv.labs.arxiv.org/html/2010.11251)
- "We define a periodic phase variable φ_i ∈ [0.0, 2π) for each leg, which represents contact phase if φ ∈ [0.0, π) and swing phase if φ ∈ [π, 2π). ... φ_i = (φ_{i,0} + (f0 + f_i)t) (mod 2π) ... We set f0 as 1.25 Hz" — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251)
- Lee 2020 foot targets are "defined in the horizontal frames of the feet (H_i)... attached below the hip joint... The z-axis of the frame is parallel to e_g and H_i x is the projection of the base x-axis onto the horizontal plane" — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251)

### Inferences
- The wheeled paper's F(ψ) is Lee 2020's F(φ) re-parameterised: substituting k = 2ψ into h(−2k³+3k²) gives h(−16ψ³+12ψ²), and into h(2k³−9k²+12k−4) gives h(16ψ³−36ψ²+24ψ−4). Both reach 1·h_s at ψ=0.5 with zero slope and return to 0 with zero slope at ψ=1.
- The repo's horizontal sweep `x = −0.05·sin(2πψ)` is a symmetric oscillation (goes −5 cm at ψ=0.25, +5 cm at ψ=0.75, back to 0 at touchdown); it is not a forward step and it is not mentioned in the paper. Net forward progression therefore comes from the wheels and the policy's xyz residuals, not from the TG.
- Stance is "do nothing": foot fixed at (0, 0, −0.2 m) under the hip in the gravity-aligned hip frame. There is no stance-phase retraction, consistent with a rolling wheel providing propulsion (paper's Eq. 3 nominal wheel velocity).
- Net hip offset applied in the repo = HIP_POSITION − HIP_OFFSETS = (+0.0149, ∓0.09525, 0) m for front legs and (+0.0321, ∓0.09525, 0) m for rear legs; i.e., the "horizontal hip frame" origin is laterally 9.5 cm outboard of the Go1 hip-joint origin and slightly forward (the sign convention of y vs. leg side follows the FR/FL/RR/RL row order).
- Trot with DF_swing = 0.4 and diagonal offset 0.5 means both diagonal pairs are in stance for φ ∈ [0.4,0.5) ∪ [0.9,1.0) (20% of the cycle) and there is never a flight phase. Walk with DF_swing = 0.225 and offsets 0.25 means at most one leg is ever in swing.

### Gaps
- The paper gives no value for h_s or h_b in the text; the values 0.1 m and 0.2 m are from the repo config only.
- The paper does not state which wheel radius R_wheel or lateral offset d^base is used in Eq. 3 (see Key question 8 for the URDF-derived estimate).
- The repo's deployed policy does not implement Eq. 3 (no nominal wheel velocity) — see Key question 9.

---

## Key question 2 — What does the policy modulate (phase, foot residuals, wheel velocity), with what scales, clips and update rates?

### Takeaway
Paper: a_t = ⟨Δφ_{1~4} ∈ R⁴, Δp^ee ∈ R¹², Δv^wheel ∈ R⁴⟩ (20 numbers, although the paper writes a_{t-1}, a_{t-2} ∈ R²²), applied at 50 Hz. Repo: `policy_outputs[0:4]·0.2` clipped ±1.0 cycle → Δφ; `[4:16]·0.2` clipped ±0.3 m → xyz residual in the horizontal hip frame; `[16:20]·5.0` clipped ±40 rad/s → wheel velocity; the joint-space residual channel exists in `PMTG.get_action` but is passed as zeros at deployment; leg joint targets are clipped ±3.0 rad.

### Cited Findings

**Paper:**
- "The action a_t consists of phase residuals Δφ_{1∼4} ∈ R⁴, end effector position residuals for the legs Δp_t^ee ∈ R¹² and wheel velocity residuals Δv_t^wheel ∈ R⁴. ... The desired end effector position for the legs is computed by p_des,t^ee = p_n,t^ee + Δp_t^ee, which is then converted into desired joint angles q_des,t^leg via inverse kinematics. These angles are tracked by proportional-derivative (PD) controllers. Similarly, the desired wheel velocity v_des,t^wheel = v_n,t^wheel + Δv_t^wheel is regulated by a proportional-integral-derivative (PID) controller. Although a PD controller could also be used for wheel velocity control, we find that the PID controller offers better stability and accuracy due to the complex friction dynamics involved." — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Update rate: "the RL policy along with the predictive module operates at a frequency of 50Hz" (sim) and "operating on the onboard Jetson Xavier NX at a frequency of 50 Hz" (hardware) — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- No action scales, clips, or PD/PID gains are given anywhere in the paper text — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)

**Repo (`policy.py::decode_action` and config):**
- `delta_phi = policy_outputs_torch[:, 0:4] * self.cfg.pmtg.delta_phi_scale; delta_phi = torch.clip(delta_phi, -max_delta_phi, max_delta_phi)` with `delta_phi_scale = 0.2`, `max_delta_phi = 1.0` — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py), [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py)
- `residual_xyz = policy_outputs_torch[:, 4:16] * residual_xyz_scale; clip(±max_residual_xyz)` with `residual_xyz_scale = 0.2`, `max_residual_xyz = 0.3` — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py), [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py)
- `residual_angle = torch.zeros(1, 12)` is passed to `pmtg.get_action(...)`, which does `self.target_joint_angles += residual_angle` — i.e., a joint-space residual path exists (`residual_angle_scale = 0.2` in config) but is unused by the deployed policy — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py), [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- `wheel_vel = policy_outputs_torch[:, 16:20] * wheel_action_scale` (5.0); `leg_actions = clip(pmtg_joints, ±clip_actions)` (3.0); `wheel_actions = clip(wheel_vel, ±clip_wheel_actions)` (40.0) — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py), [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py)
- `num_actions = 20` (config `env.num_actions`); `self.num_actions = 12 + 4  # 12 leg actions + 4 wheel actions` in `Policy.__init__` refers to the *decoded* motor-command vector — [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py), [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)
- PD gains: `leg_stiffness = 40.0  # [N*m/rad]`, `leg_damping = 1.0  # [N*m*s/rad]`; wheels `Kp=0, Kd=2.0` (pure velocity damping, i.e., τ = 2.0·(v_des − v)) — [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py), [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)
- `action_scale = 0.25` is defined in the config ("target angle = actionScale * action + defaultAngle") but is not referenced by the PMTG decode path — [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py)
- The MuJoCo env computes torques as `kp*(target_pos − pos) + kd*(target_vel − vel)` per actuator — [legged_env.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/envs/legged_env.py)
- Control rate in sim2sim: `config/wheeled_legged.yaml` has `sim_dt: 0.002`, `control_dt: 0.01`; `main.py` `__main__` uses `sim_dt=0.002, control_dt=0.01` (100 Hz) while the `WheeledSim` constructor default is `control_dt: float = 0.02` (50 Hz); `decimation = int(control_dt / sim_dt)` — [wheeled_legged.yaml](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/config/wheeled_legged.yaml), [main.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/main.py)

**Lineage policy outputs:**
- Iscen 2018: "It computes 3 parameters for the TG (frequency f, amplitude a and walking height h) and 8 actions for the legs of the robot (u_fb) that will directly be added to the TG's calculated leg positions (u_tg). ... Since the policy dictates the frequency at each time step, it dictates the step-size that will be added to TG's phase. This eventually allows the policy to warp time"; "The action space for the policy is 11 dimensional" — [arXiv 1910.02812 PDF](https://arxiv.org/pdf/1910.02812)
- Lee 2020: "The policy outputs f_i's and target foot position residuals (Δr_fi,T), and the target foot position for the i-th foot is r_fi,T := F(φ_i) + Δr_fi,T"; action is 16-dimensional (per leg one frequency offset plus three position residuals) — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251), [ar5iv 2010.11251](https://ar5iv.labs.arxiv.org/html/2010.11251)
- arXiv 2506.20036 LLP: "Our 15-dimensional action space consists of trajectory generator frequency, step length, standing height" plus 12 residuals for the 3D position of each foot; HLP outputs 8-D x/y footstep offsets; scales/clips not specified — [arXiv 2506.20036 HTML](https://arxiv.org/html/2506.20036)
- ETG (2109.06409): "residual control signal: a_RL(t) = π(s) + ε", "generate control signal: a(t) = a_ETG(t) + a_RL(t)", with ε ~ N(0,1) exploration noise; the sum is "a vector representing the desired angle of each joint, and the desired angle is tracked by the joint-level PD controller" — [arXiv 2109.06409 PDF](https://arxiv.org/pdf/2109.06409)

### Inferences
- With `delta_phi_scale = 0.2` and `max_delta_phi = 1.0`, the phase clip is only binding when the raw network output exceeds ±5; since Δφ is a per-step offset to a time-driven clock (not integrated), the policy can shift each leg's phase by up to a full cycle instantaneously but cannot permanently change the frequency.
- The xyz residual clip ±0.3 m is larger than the leg's nominal reach budget around z=−0.2 m (leg length 0.426 m), so in practice the IK `clip(..., -1, 1)` on the knee argument is the effective limit.
- The wheel clip ±40 rad/s at a wheel radius ≈0.075 m (see Key question 8) corresponds to a rim speed of ≈3.0 m/s — twice the configured max command of 1.5 m/s.
- Actor network input dimension at deployment = 83 (obs) + latent dim of `adaptation_module.jit`; the latent dimension is not stated in any text file (gap).

### Gaps
- Paper-level scales, clips, and PID wheel gains are not reported; only the repo's PD/velocity-damping values are available.
- The latent dimension of the adaptation module and the actor hidden sizes are only inside the TorchScript binaries (`sim/policy_manager/runs/PMTG_flat/Dec06/actor.jit`, 855,818 bytes; `adaptation_module.jit`, 554,098 bytes), which I did not download or execute.

---

## Key question 3 — Full reward tables (term, formula, weight) per paper; which terms impose the gait vs. only regularise

### Takeaway
In the wheeled paper none of the 12 reward terms references foot contact, swing/stance timing, or clearance: the gait is imposed entirely by the trajectory generator, and a `−0.3·‖a_t‖` residual penalty keeps the policy close to it; everything else is velocity tracking or regularisation. Lee 2020 similarly relies on the FTG for gait structure, with only a foot-clearance term touching swing behaviour. arXiv 2506.20036 is the exception, adding explicit footstep-target and swing-phase rewards.

### Cited Findings

**Yang et al. 2026 (arXiv 2601.10723), Table II "Setting of reward functions", verbatim (term / r_i / w_i):**
- Forward velocity tracking / exp{−4(v_x^cmd − v_x)²} / 2
- Lateral velocity tracking / exp{−4(v_y^cmd − v_y)²} / 2
- Angular velocity tracking / exp{−4(ω^cmd − ω)²} / 3
- Residual penalty / ‖a_t‖ / −0.3
- Orientation / ‖g_xy‖² / −2
- Linear velocity (z) / v_z² / −2
- Angular velocity (xy) / ‖ω_xy‖² / −0.05
- Joint accelerations / ‖q̈‖² / −2.5×10⁻⁷
- Joint torques / ‖τ‖² / −10⁻⁵
- Action smoothness / (a_t + a_{t−2} − 2a_{t−1})² / −0.01
- Collision / n_collision / −2
- Energy Efficiency / ‖τ·q̇‖² / −1×10⁻⁵
— [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- "All methods are trained with the same set of reward functions outlined in Table II, with an exception for the baseline method. Due to the absence of a nominal gait, the baseline method omits the residual penalty from its reward function." — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Energy metric used in evaluation (not the reward): "p_cost = Σ_{i=1}^{16} |τ_i|·|q_i|, where τ_i and q_i represents the torque and the velocity of the i-th joint" — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Gait selection is not a reward term but a sampling rule: gait i sampled "with the probabilities proportional to exp(−p_{t,est,i}/τ)/Σ_i exp(−p_{t,est,i}/τ)", with τ annealed "starting from a high value that encourages exploration and gradually decreasing" (no values given) — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)

**Lee et al. 2020 (teacher reward, Supplementary S4):**
- Total: "0.05·r_lv + 0.05·r_av + 0.04·r_b + 0.01·r_fc + 0.02·r_bc + 0.025·r_s + 2·10⁻⁵·r_τ" — [ar5iv 2010.11251](https://ar5iv.labs.arxiv.org/html/2010.11251)
- r_lv = exp(−2.0(v_pr − 0.6)²) if v_pr < 0.6; 1.0 if v_pr ≥ 0.6; 0.0 for zero command. r_av = exp(−1.5(ω_pr − 0.6)²) if ω_pr < 0.6; 1.0 otherwise. r_b = exp(−1.5 v_o²) + exp(−1.5‖ω_xy‖²). r_fc = Σ over swing legs of indicator/|I_swing| (foot above scanned surrounding heights). r_bc = −|I_c,body \ I_c,foot|. r_s = −‖(r_f,d)_t − 2(r_f,d)_{t−1} + (r_f,d)_{t−2}‖. r_τ = −Σ|τ_i|. No slip reward, no joint-speed reward — [ar5iv 2010.11251](https://ar5iv.labs.arxiv.org/html/2010.11251)

**arXiv 2506.20036 (reward terms; κ weights not numerically given):**
- Footstep target: κ_FT·[2∏h_{i,t} + 1]·Σ h_{i,t}[1 + 0.5(1 − d_{i,t}/d_hit)], d_hit = 7.5 cm, hit requires ≥5 N contact; Velocity toward target κ_VT·Σ ḋ_{i,t}; Smoothness κ_S·‖a_t − 2a_{t−1} + a_{t−2}‖₂; Foot slip −κ_SL·(count of feet with xy displacement >0.02 m while in contact at t and t−1); Foot stay κ_FS·Σ_{i∉N} h_{i,t}[1 + ½(1 − d_{i,t}/d_hit)]; Collision −κ_C·g; "TG swing phase: 𝟙_S(φ_t)·f_PMTG"; end-to-end extras κ_VX·clip(v_x, −∞, 0.5) with κ_VX = 1.0 and −κ_VY·|v_y| — [arXiv 2506.20036 HTML](https://arxiv.org/html/2506.20036)

**Iscen 2018:**
- "R = v_max · exp(−(v_R − v_T)² / (2 v_max²))" where "v_max is the maximum desired velocity for the task, v_R − v_T are the robot's actual velocity and the target velocity at the current timestep"; "maximum reward when the robot is within the range (20% of the top speed) of the desired speed" — [arXiv 1910.02812 PDF](https://arxiv.org/pdf/1910.02812)

**ETG (2109.06409):**
- "r_t = (1 − λ)(P_{t−1} − P_t)·d_t − λ·Δe(t)" (Eq. 5), "where P_t represents the robot position, d_t is the desired direction, and Δe(t) represents the consumed energy. The weight λ ∈ (0,1)" (no value given) — [arXiv 2109.06409 PDF](https://arxiv.org/pdf/2109.06409)

### Inferences
- Gait-imposing vs. regularising in the wheeled paper: zero reward terms impose the gait; the TG does. The only term that interacts with the TG is "Residual penalty ‖a_t‖, −0.3", which (because a_t contains Δφ, Δp^ee and Δv^wheel) pulls the policy toward the nominal gait and nominal wheel velocity. All other terms are generic legged_gym-style tracking/regularisation.
- Because the collision term counts "collisions on parts of the robot's body" and there is no foot-contact or air-time term, nothing in the reward prevents the policy from suppressing swing entirely via residuals; the paper reports the policy does raise step height during lateral motion, i.e., it modulates the TG rather than fighting it.
- The displacement term sign in the ETG reward as printed ((P_{t−1} − P_t)·d_t) rewards moving against d_t; this is likely a typo (also flagged by the WebFetch reader).

### Gaps
- The wheeled paper gives no episode-level terms (termination penalty, alive bonus) and no per-term scaling by dt; whether the weights are multiplied by dt as in legged_gym is not stated.
- κ weights for 2506.20036 and λ for ETG are not given in the texts.

---

## Key question 4 — Observations given to the policy (including the gait-state vector and history), and what the critic sees

### Takeaway
Paper: o_t = ⟨ω_t ∈ R³, g_t ∈ R³, q^leg ∈ R¹², q̇ ∈ R¹⁶, p_t ∈ R¹⁸ (sin 2πφ_{1~4}, cos 2πφ_{1~4}, Δφ_{1~4}, f, DF_swing, v_n^wheel ∈ R⁴), z_t ∈ R³ (estimated v_xy, h), v^cmd ∈ R³, a_{t−1}, a_{t−2}⟩ with history H = 6; the critic additionally sees privileged x_t (ground friction, restitution, wheel contact forces, disturbance forces). Repo: 83-d observation = [ω·0.25, g, (q−q_default)·1.0, q̇·0.05 (wheels ×0.1 extra), 14-d gait state (Δφ, cos, sin, f, DF), a_{t−1} (16-d decoded), a_{t−2} (16-d decoded), cmd·(1,1,0.25)], a 6×83 history fed to an "adaptation module" whose latent is concatenated to the actor input.

### Cited Findings

**Paper:**
- "we use a history length H=6 for our robot" (O_t^H ≜ ⟨o_t, o_{t−1}, ..., o_{t−H+1}⟩) — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- "Sensor measurements include angular velocity ω_t ∈ R³, base orientation g_t ∈ R³, the robot's leg configuration q_t^leg ∈ R¹² and the joint velocity q̇_t ∈ R¹⁶" — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- "The augmented nominal gait state p_t ∈ R¹⁸ is described by each leg's phase, gait frequency, duty factor and nominal wheel velocities, expressed as [sin 2πφ_{1∼4}, cos 2πφ_{1∼4}, Δφ_{1∼4}, f, DF_swing, v_n^wheel]" (Eq. 4; the third entry is garbled in the PDF text layer and reads "Δφ_{1∼4}" by dimensional count 4+4+4+1+1+4 = 18) — [arXiv 2601.10723 PDF](https://arxiv.org/pdf/2601.10723)
- "Estimated robot states z_t include the planar linear velocity v_xy,t^base ∈ R² and the base height h_t^base ∈ R, calculated with the observation history O_t^H using a filter or a neural network trained to be an estimator" — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- "Previous actions from the past two time steps a_{t−1}, a_{t−2} ∈ R²²" — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Full actor obs (Eq. 5): "o_t = ⟨ω_t, g_t, q_leg,t, q̇_t, p_t, z_t, v_t^cmd, a_{t−1}, a_{t−2}⟩" — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Critic: "its observation space can be augmented to include privileged information x_t, such as ground friction, restitution, wheel contact forces, disturbance forces" — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Estimator: "we use a multi-layer perceptron (MLP) as a state estimator. This MLP is trained via supervised learning in simulations and subsequently deployed in the real world to estimate the robot's planar linear velocity v_xy,t^base ∈ R² and base height h_t^base ∈ R" — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)

**Repo (`policy.py::construct_scaled_obs`, `PMTG.py::update_observation`, config):**
- `raw_obs_numpy = concat(base_ang_vel * obs_scales.ang_vel  # 3, projected_gravity  # 3, (dof_pos - default_dof_pos) * obs_scales.dof_pos  # 12, scaled_dof_vel  # 16, cpg_phase_info  # 14, self.action_numpy  # 16, self.last_action_numpy  # 16, user_cmds * command_scale  # 3)`; `num_actor_observations = 83`; `num_observation_history = 6` — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py), [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py)
- Gait-state vector in the repo (14-d): `observation = cat((self.delta_phi  # 4, self.cos_phi  # 4, self.sin_phi  # 4, self.base_frequency_tensor  # 1, self.duty_factor  # 1))` — no nominal wheel velocities — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Obs scales: `lin_vel = 1.0, ang_vel = 0.25, height = 1.0, dof_pos = 1.0, dof_vel = 0.05, wheel_dof_vel = 0.1`, `clip_observations = 100.0`; `scaled_dof_vel = dof_vel * 0.05; scaled_dof_vel[[3,7,11,15]] *= 0.1` (wheel velocities net scale 0.005); `command_scale = [lin_vel, lin_vel, ang_vel]` — [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py), [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)
- Wheel joint positions are removed from the position observation: `dof_pos = np.delete(dof_pos, [3, 7, 11, 15])` — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)
- Default joint angles used for the position offset: hip ∓0.1 (FR/RR −0.1, FL/RL +0.1), thigh 1.08, calf −2.16, wheel 0.0 rad — [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py)
- Action history stores the decoded motor command, not the raw policy output: `actions = cat([leg_actions, wheel_actions])` (12 clipped joint targets + 4 clipped wheel velocities); `self.last_action_numpy = self.action_numpy.copy(); self.action_numpy = actions.copy()` — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)
- Base linear velocity is NOT in the 83-d vector; the history-conditioned latent replaces z_t: `latent = adaptation_module.forward(obs_history.reshape(-1))`; `action = body.forward(cat((actor_obs, latent)))` — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)
- History buffer initialisation: on the first step the history is tiled with the current obs (`np.tile(raw_obs_numpy, (6,1))`), then rolled — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)
- Config also lists `num_supervised_observations = 3` and `num_vae_recovered_observations = 34` — [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py)
- The MuJoCo state manager exposes both ground-truth and sensor states ("noisy state: imu_acc, imu_omega, imu_quat, lin_vel, q, dq, tau, foot_contact_self / ground truth state: base_position, base_quat, base_velocity, base_ang_velocity"); `policy.update()` reads `base_ang_vel`, `projected_gravity`, `dof_pos`, `dof_vel` (ground-truth properties of the env) — [state.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/state_manager/state.py), [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)

**Lineage observations:**
- Iscen 2018: "The observation includes the robot's roll and pitch and angular velocities along these two axes received (IMU sensor reading, 4 dimensions total). Overall the policy uses 7 input dimensions: 4 observation dimensions, the desired velocity as the control input, and the phase of the TG represented by sin(φ), cos(φ)." — [arXiv 1910.02812 PDF](https://arxiv.org/pdf/1910.02812)
- Lee 2020 (Table S4): o_t = desired direction (2), desired turning direction (1), gravity vector (3), base angular velocity (3), base linear velocity (3), joint positions and velocities (24), FTG phases sin/cos (8), FTG frequencies (4), base frequency f_0 (1), joint position error history (24), joint velocity history (24), previous foot target history (24); teacher privileged x_t: terrain normal at each foot (12), height scan around each foot (36), foot contact forces (4), foot/thigh/shank contact states (4 each), foot–ground friction coefficients (4), external force on base (3) — [ar5iv 2010.11251](https://ar5iv.labs.arxiv.org/html/2010.11251)
- Lee 2020 student history: "h_t := o_t \ {f_o, joint history, previous foot position targets}", TCN input "H = {h_{t−1}, ..., h_{t−N−1}}", N = 100 (2 s) default; "Joint position errors and velocities measured at −0.01 s and −0.02 s are contained in o_t, which is the same as the input to the learned model of the joint-level PD controller" — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251)
- 2506.20036 LLP: "O_t = {x, ẋ, τ, O, c, p, f, cos φ, sin φ, a_{t−1}, a_{t−2}, F}" (foot positions in hip frame R¹², joint torques R¹², IMU roll/pitch/rates R⁴, contact states {0,1}⁴, distances to targets R⁸, active-feet multi-hot {0,1}⁴, terrain scan F) — [arXiv 2506.20036 HTML](https://arxiv.org/html/2506.20036)
- ETG: "roll, pitch, yaw from the IMU; joint angle and joint angular velocity for each leg joint; four binary foot-contact values; estimated body velocity; the TG signal"; "The distilled student policy drops the body-velocity input" — [arXiv 2109.06409 PDF](https://arxiv.org/pdf/2109.06409)

### Inferences
- Dimensional check of the repo: 3+3+12+16+14+16+16+3 = 83, matching `num_actor_observations = 83`. The paper's count is 3+3+12+16+18+3+3+22+22 = 102 (or 98 with 20-d actions), so the public policy was trained with a different observation layout than the paper describes.
- `num_vae_recovered_observations = 34` = 3 (ω) + 3 (g) + 12 (q_leg) + 16 (q̇): the adaptation module is very likely a DreamWaQ-style VAE that reconstructs the proprioceptive block and regresses the 3 "supervised" quantities (v_xy, h). This is inferred from the dimension match only.
- The stored "previous actions" in the repo are post-IK joint targets (rad) and wheel velocities (rad/s), so the paper's "action smoothness (a_t + a_{t−2} − 2a_{t−1})²" term, if computed on the same quantities in training, penalises joint-target jerk rather than raw residual jerk.

### Gaps
- The paper never gives the critic's full input list or network sizes.
- The adaptation-module latent size and whether it is trained as a VAE is not stated in any text source; only the config field names hint at it.
- Observation noise levels used in training are not reported.

---

## Key question 5 — Training details: algorithm, environments, iterations, curriculum, domain randomisation, learning rate, action noise

### Takeaway
Wheeled paper: Isaac Gym / legged_gym, 4096 robots on one RTX 4090, ~3 h, 4000 epochs, 20 s episodes terminated on base contact, sim dt 0.001 s, policy 50 Hz; the only curriculum is annealing the gait-sampling temperature τ; the algorithm name, learning rate, noise and domain-randomisation ranges are not stated. Lee 2020: TRPO teacher (γ 0.995, KL 0.01, batch 80 000, 10 000 iterations, ≈12 h) then DAgger student (Adam 5e-4, batch 20 000, 4000 iterations, ≈4 h). 2506.20036: PPO, 4000 envs, 400 000 samples/update, 750 iterations. Iscen 2018: ARS or PPO in PyBullet, <1000 rollouts with a 77-parameter linear policy. ETG: SAC alternating with an evolutionary TG update.

### Cited Findings

**Wheeled paper:**
- "The simulation environment is built in the IsaacGym simulator based on the legged-gym repository. The training is executed using a single NVIDIA RTX 4090 GPU, accommodating 4096 robots in parallel. The training process spanned approximately 3 hours in real-time. We set the maximum episode duration to 20 seconds, with episodes terminating either upon the robot's base contacting the ground. The simulation time step dt is set to 0.001 seconds to ensure accurate dynamics simulation, and the RL policy along with the predictive module operates at a frequency of 50Hz." — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- "For fair comparison, we set all training hyper parameters to be consistent across all methods and the training lasts for 4000 epochs." — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Curriculum: "annealing the temperature parameter τ over the training iterations, starting from a high value that encourages exploration and gradually decreasing to a lower value that emphasizes exploitation" (no τ schedule given) — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Power prediction network: "forecasts the power consumption of each gait pattern over a 1s horizon (roughly a single gait cycle). The network takes as input the robot's observation o_t and outputs the predicted power consumption p_{t,est} ∈ R³"; "trained in simulation along with the residual RL policy" — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Robustness training/evaluation pushes: "random velocity perturbations δv_max^base along the forward and lateral directions of the robot's trunk, with disturbances updated every 15 seconds. Maximum perturbation velocities of 0.5 m/s and 0.7 m/s are tested" (the same paragraph also mentions "the maximum push velocity of 0.9 m/s", which does not appear in Table III) — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- The paper does not name the RL algorithm (PPO is not mentioned in the text), nor learning rate, entropy/noise std, network sizes, or domain-randomisation ranges — [arXiv 2601.10723 PDF](https://arxiv.org/pdf/2601.10723) (grep for "PPO", "learning rate", "hidden", "randomiz" returned nothing relevant)
- Repo-side training-time gait randomisation (only active when `train_mode=True`, which the deployed config sets to `False`, and the call `self.randomize_gait(index_list)` is commented out in `reset()` with "# FIXME: remove random phase"): trot → initial phase shifted by U(0,1) globally plus U(−0.1,0.1) per leg for legs 2–4, `duty_factor ~ U(0.3, 0.5)`, `base_frequency ~ U(0.8, 1.6)`; walk → per-leg jitter U(−0.05,0.05), DF U(0.2,0.25), f U(0.6,1.0); driving → DF 0, f U(0.0,1.0); `"hybrid"` branch is `# TODO:hybrid sampling / pass` — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Repo command ranges: `lin_vel_x = [-1.5, 1.5]`, `lin_vel_y = [-0.7, 0.7]`, `ang_vel_yaw = [-1.0, 1.0]`, `resampling_time = 10.0`, `num_commands = 3` — [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py)

**Lee 2020:**
- Teacher Table S7: discount factor 0.995; KL-d threshold 0.01; max. episode length 400; CG damping 1e-1; CG iteration 50; batch size 80000; total iterations 10000 — [ar5iv 2010.11251 (tail)](https://ar5iv.labs.arxiv.org/html/2010.11251)
- Student Table S8 (TCN-N / GRU): initial learning rate 5e-4 / 2e-4; learning rate decay exp(0.995, 100); max. episode length 400; batch size 20000 / 10000; minibatches 5; epochs 4; total iteration 4000; Adam — [ar5iv 2010.11251 (tail)](https://ar5iv.labs.arxiv.org/html/2010.11251)
- Student networks Table S6: TCN-1 (seq 1, 60 ch, 161960 params), TCN-20 (20, 44, 158300), TCN-100 (100, 34, 158070), GRU (TBPTT 100, 159640) — [ar5iv 2010.11251 (tail)](https://ar5iv.labs.arxiv.org/html/2010.11251)
- "Teacher training time ≈ 12 h. Student training ≈ 4 h"; terrain curriculum: 10 particles per terrain type, transition probability 0.8, 6 trajectories per particle, update every 10 iterations, replay probability 0.05, traversability band [0.5, 0.9], speed threshold 0.2 m/s; terrains Hills / Slippery Hills (friction N(0.3,0.1)) / Steps / Stairs with friction N(0.7,0.2), friction clipped ≥0.1; simulator RaiSim; actuator network with 6-d input (position error and velocity at t, t−0.01, t−0.02 s) — [ar5iv 2010.11251](https://ar5iv.labs.arxiv.org/html/2010.11251)
- "The neural network policy runs at 400 Hz on an onboard CPU (Intel i7-5600U, 2.6–3.2GHz, dual-core 64-bit)" — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251)

**arXiv 2506.20036:**
- "We use the proximal policy optimization (PPO)" with GAE; 4,000 parallel Isaac Gym environments; 100 steps per env → 400,000 samples per update; 750 iterations (300M samples); "The policy and value networks are parameterized as separate multilayer perceptrons with two hidden layers of size 128"; target randomisation: step length U(0, 0.2) m, heading U(0°, 360°), per-target shift U(−0.1, 0.1) m; training terrain "90% infill, height variation up to 5 cm"; learning rate, curriculum, DR not given — [arXiv 2506.20036 HTML](https://arxiv.org/html/2506.20036)

**Iscen 2018:**
- "As the training algorithm we use both Evolutionary Strategies (specifically ARS) and Reinforcement Learning (specifically PPO)"; PyBullet Minitaur; speed profile 0 → 0.4 m/s → 0; "random directional perturbation forces (up to 60N vertical, 10N horizontal)"; "Each rollout ends either at 25 s or when the robot falls"; "two-layer fully connected neural network (up to 200 neurons per layer) as well as a simple linear policy (77 parameters)"; "it is possible to learn good policies with ES in fewer than 1000 rollouts" (ES with 8 directions per iteration) — [arXiv 1910.02812 PDF](https://arxiv.org/pdf/1910.02812)

**ETG (2109.06409):**
- Algorithm 1 (ETG): inputs motion prior φ_0, n control points, learning rate α; loop: sample n control points from the current foot trajectory, add noise to generate K trajectories, for each k solve Eq. (10) for RBF parameters φ_k, compute ∇φ_k = φ − φ_k, evaluate fitness r_k; Algorithm 2 (ETG-RL): alternate an "ETG phase" (Algorithm 1, transitions appended to replay buffer B) and an "RL phase" of at most E steps where a(t) = a_ETG(t) + a_RL(t) and Q/π are updated — [arXiv 2109.06409 PDF](https://arxiv.org/pdf/2109.06409)
- RL: SAC ("off-policy actor-critic algorithm that maximizes both the expected reward and entropy"); 9 PyBullet tasks (S1–S9); four seeds; TG: "c0(t) = A·sin(ωt), c1(t) = A·sin(ωt + B)" into an RBF layer "V_i(t) = exp(−((c0(t) − μ_{i,0})² + (c1(t) − μ_{i,1})²)/σ_RBF²)", μ_{i,j} = c_j((i−1)T/(H−1)), linear read-out "P = W V + b"; sim-to-real by "domain adaptation... calibrating the dynamic parameters in simulation" and behaviour cloning into a student without body velocity; code at github.com/PaddlePaddle/PaddleRobotics — [arXiv 2109.06409 PDF](https://arxiv.org/pdf/2109.06409)

### Inferences
- "4000 epochs" with 4096 envs over ~3 h on legged_gym almost certainly means 4000 PPO iterations of rsl_rl (24 steps/env per iteration would give ≈393M samples), but the paper never names PPO or the rollout length.
- The absence of any gait-randomisation in the deployed repo (`set_gait` fixed values; `randomize_gait` commented out) suggests the released "PMTG_flat" checkpoint was trained with a fixed trot f=1.2 Hz, DF=0.4.

### Gaps
- Wheeled paper: no learning rate, no PPO clip/entropy, no action-noise std, no network sizes, no DR ranges, no τ schedule, no power-network loss or architecture.
- Lee 2020: number of parallel environments not found in the text layer or ar5iv tail; the latent dimension is not given explicitly (Table S5 lists layer widths tanh(72), tanh(64), tanh(256), tanh(128), tanh(64), GRU(68), relu(196) without clear column assignment).
- ETG: K, α, n, E, A, ω, B, H, σ_RBF and SAC hyperparameters are not in the paper text (would need the PaddleRobotics code).

---

## Key question 6 — Speeds, gait frequencies and duty factors used; evidence of high speed or flight-phase gaits

### Takeaway
All PMTG-family controllers surveyed are slow-to-moderate: the wheeled paper evaluates v_x ∈ [−1,1] m/s (trot 1.2 Hz, 40% swing; walk 0.8 Hz, 22.5% swing; driving 0 Hz), the repo config commands up to ±1.5 m/s and its demo script drives at 1.4 m/s; Lee 2020 reports 0.25–0.45 m/s measured and trot only; Iscen 2018 reaches 0.8 m/s fast-walking and a 0.4 m/s bounding gait that "moves forward by jumping" on Minitaur; 2506.20036 clips its velocity reward at 0.5 m/s; ETG reports no speeds. No source documents a sustained flight-phase gait at high speed from a PMTG controller.

### Cited Findings
- Wheeled paper evaluation commands: "We respectively sample v_x^cmd ∈ [−1,1] m/s, v_y^cmd ∈ [−0.7,0.7] m/s and ω^cmd ∈ [−0.7,0.7] rad/s for each task" (Fig. 5 caption); robustness tests with v_x, v_y, ω ∈ [−1,1] — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Wheeled paper gait parameters: trot f = 1.2 Hz, DF_swing = 0.4; walk f = 0.8 Hz, DF_swing = 0.225; driving f = 0, DF_swing = 0 (Table I) — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Wheeled paper headline results: "reduces energy consumption by up to 35% compared to fixed-gait approaches while maintaining comparable velocity tracking performance"; Table III recovery rates for the full method 100 % / 100 % / 99.8 % / 99.7 % at 0.5 m/s pushes and 98.7 / 97.6 / 91.7 / 93.8 % at 0.7 m/s, vs. "PMTG" 68.5 / 67.8 / 61.2 / 60.4 % and 58.4 / 57.3 / 56.8 / 54.3 % — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Wheeled paper hardware observation: "an increase in the legs' stepping height is observed during lateral movements compared with yaw rate tracking" and "During stationary and forward movement phases, the wheel positions relative to the robot's base remain nearly constant" — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Repo demo command script: `{"duration": 7, "vel": [1.4, 0, 0.0]}, {"duration": 4, "vel": [0.0, 0.4, 0.0]}, {"duration": 3, "vel": [0.0, 0.0, 0.5]}, {"duration": 5, "vel": [0.0, 0.0, 0.0]}` with 20 % ramp in/out of each segment — [automaic_command_generator.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/command_manager/automaic_command_generator.py)
- Repo command ranges `lin_vel_x = [-1.5, 1.5]` — [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py)
- Lee 2020: measured average speeds 0.452 m/s (moss), 0.338 m/s (mud), 0.248 m/s (vegetation); baseline 0.199 / 0.197 m/s; "the presented controller only exhibits the trot gait. This is narrower than the range of gait patterns discovered by quadrupeds in nature"; f0 = 1.25 Hz — [ar5iv 2010.11251](https://ar5iv.labs.arxiv.org/html/2010.11251), [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251)
- Iscen 2018: tasks "slow walking (up to 0.4 m s⁻¹), fast walking (up to 0.8 m s⁻¹) and bounding (up to 0.4 m s⁻¹)"; "The only behavior provided by the TG is swinging front and back legs in half period phase difference (Fig. 6b)"; real robot: "Fast walking mostly completed, but legs slipped at higher speeds. PPO-trained bounding policies were the most stable, moving forward by jumping" — [arXiv 1910.02812 PDF](https://arxiv.org/pdf/1910.02812), [ar5iv 1910.02812](https://ar5iv.labs.arxiv.org/html/1910.02812)
- Iscen 2018 asymmetric swing/stance timing: t' = φ_leg/(2(1−β)) if 0 < φ_leg < 2πβ, else 2π − (2π − φ_leg)/(2β), "where β defines the proportion of the duration of the swing phase to the stance phase" (no β value given) — [arXiv 1910.02812 PDF](https://arxiv.org/pdf/1910.02812)
- 2506.20036: swing set "S = [0.25π, 0.75π] ∪ [1.25π, 1.75π]" (50 % of cycle in swing, diagonal pairs); no m/s speed reported; end-to-end reward clips v_x at 0.5 m/s; simulation only on Aliengo — [arXiv 2506.20036 HTML](https://arxiv.org/html/2506.20036)
- ETG: a task named "Gallop: Gallop over planks with wide gap (width=50cm)" with scores ETG-RL 4465.5±514.2 vs. fixed TG-RL 3196.3±563.8 vs. CPG-RL 1525.3±291.8; no speed, duty factor or aerial-phase analysis is reported — [arXiv 2109.06409 PDF](https://arxiv.org/pdf/2109.06409)

### Inferences
- With the repo's velocity clip of ±40 rad/s and a ≈0.075 m wheel (Key question 8), the wheel-driven ceiling is ≈3 m/s, but no source shows the controller commanded above 1.5 m/s.
- The wheeled trot (stance 60 %) and walk (stance 77.5 %) are both below the duty factors at which a flight phase could occur; the TG family as implemented here cannot represent a flight phase because a leg's swing fraction and the diagonal offset of 0.5 guarantee ≥2 feet in nominal stance. A flight phase would require DF_swing > 0.5 in a trot, which the training randomisation range U(0.3, 0.5) never samples.
- The only PMTG result with an aerial phase is Iscen's Minitaur bounding at ≤0.4 m/s, which came from a different (hand-tuned, half-period front/back) TG, not from a trot TG being pushed faster.

### Gaps
- No PMTG-family source reports a maximum achieved speed for the wheeled robot; the 1.4 m/s in the repo's command list is a demo setting, not a measured result.
- No source in this lineage reports gait frequency above 1.6 Hz (upper end of the repo's trot randomisation range) or a Froude-number analysis.

---

## Key question 7 — How Lee 2020 distilled the privileged teacher into a student with the trajectory generator in the loop

### Takeaway
The FTG is a fixed, non-learned block shared by teacher and student: both output the same 16-d action (per-leg frequency offset f_i plus 3-d foot residual Δr), which is added to F(φ_i), converted by analytic IK and tracked by the actuator-network-modelled PD loop. The teacher (MLP on privileged x_t → latent l̄_t, then action ā_t) is trained by TRPO; the student is a TCN over N=100 proprioceptive frames trained by supervised DAgger with loss (ā_t − a_t)² + (l̄_t − l_t)², so the student must reproduce both the teacher's action and its terrain latent while the FTG phases evolve under the student's own f_i outputs.

### Cited Findings
- "We use the PMTG architecture [34] to integrate a neural network to regulate the controller. Our implementation consists of four identical foot trajectory generators (FTGs) and a neural network policy." — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251)
- "The policy network is constructed by two MLP blocks... The MLP encoder embeds x_t into a latent vector l_t. The command and robot states are not included in x_t, so l_t contains only the terrain- and contact-related features. ... Then l_t and o_t are provided to the subsequent MLP" — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251)
- "The policy outputs f_i's and target foot position residuals (Δr_fi,T), and the target foot position for the i-th foot is r_fi,T := F(φ_i) + Δr_fi,T. The tracking control is done using analytic inverse kinematics (IK) and joint position control." — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251)
- "The proprioceptive student policy only has access to o_t. A key hypothesis here is that the latent features l_t can be (partially) recovered from a time series of proprioceptive observations, h_t, which is defined as h_t := o_t \ {f_o, joint history, previous foot position targets}." — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251)
- "The student policy uses a temporal convolutional network (TCN) encoder. The input to the TCN encoder is H = {h_{t−1}, ..., h_{t−N−1}}, where N is the history length. The encoder is fully convolutional and consists of three dilated causal convolutional layers, interleaved with strided convolutional layers that reduce dimensionality." — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251)
- Loss: "L = (ā_t − a_t)² + (l̄_t − l_t)²" (bar = teacher targets) — [ar5iv 2010.11251](https://ar5iv.labs.arxiv.org/html/2010.11251)
- "We employ the dataset aggregation strategy (DAgger) [38]. Specifically, training data is generated by rolling out trajectories by the student policy. For each visited state, the teacher policy computes its embedding and action vectors. These outputs of the teacher policy are used as supervisory signals associated with the corresponding states." — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251)
- Memory ablation: "N is varied from 1 (corresponding to 20 ms of memory) to 100 (2 s of proprioceptive memory). The latter is the default setting used in our deployed controller"; "Memory length does have a strong effect on the controller's ability to traverse a step" — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251)
- Deployment: "When the student controller is deployed, the quantities in o_t are replaced with readings from the proprioceptive sensors and the base velocity and orientation are provided by a state estimator [37]"; policy at 400 Hz on an i7-5600U — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251)
- Student hyperparameters (Table S8) and timings (teacher ≈12 h, student ≈4 h) as listed under Key question 5 — [ar5iv 2010.11251 (tail)](https://ar5iv.labs.arxiv.org/html/2010.11251)
- A decoder is trained afterwards (Table S9: lr 1e-4, decay exp(0.99,100), batch 20000, 2 minibatches, 10 epochs, 1000 iterations, L2 1e-4) to reconstruct x_t from the TCN latent using cross-entropy for contact states and a Gaussian NLL for the rest; "the parameters of the policy network are fixed during decoder training" — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251), [ar5iv 2010.11251 (tail)](https://ar5iv.labs.arxiv.org/html/2010.11251)

### Inferences
- Because the FTG phase φ_i depends on the integrated frequency offsets, the student and teacher see different phase histories when the student deviates; DAgger's "label the student's visited states" is what makes the TG-in-the-loop distillation consistent (the teacher's label is computed at the student's actual φ_i).
- The wheeled paper (2026) does not use teacher–student distillation; it uses an asymmetric actor–critic (privileged critic) plus a supervised MLP estimator/adaptation module on a 6-frame history — a much shorter memory than Lee's 100-frame (2 s) TCN.

### Gaps
- The teacher latent dimension and the exact TCN channel/kernel layout per layer (Table S5) could not be reliably read from the text layer.
- Number of parallel RaiSim environments per TRPO iteration is not stated in the available text.

---

## Key question 8 — Platform facts: mass, leg lengths, wheel radius, control frequency, and whether the policy is stateless at deployment

### Takeaway
Paper: modified Unitree Go1, "total weight of 16 kg", 16 DoF (12 leg + 4 Tmotor AK80-6 wheel motors), 50 Hz policy on a Jetson Xavier NX. Repo URDF sums to 14.66 kg; legs are Go1 (0.213 m thigh, 0.213 m calf, 0.08 m hip offset); the tire is a 0.075 m-radius cylinder (inferred from geometry); sim2sim runs at 100 Hz control / 500 Hz physics (yaml and `__main__`) while the class default is 50 Hz. The deployed policy is a feed-forward MLP (no recurrent state) but it is not clock-free: it needs the TG phase clock (driven by elapsed time since reset), a 6-frame observation buffer and a 2-step action buffer.

### Cited Findings
- "our prototype is built upon the Unitree Go1 quadruped robot, with a total weight of 16 kg. For each leg, we replace the standard foot with a rubber tire and incorporate a Tmotor AK80-6 motor to drive the wheel. This modification results in a robot possessing a total of 16 degrees of freedom (DoF): 12 DoF from the original leg joints and 4 additional DoF from the wheel actuators." — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Hardware design files are linked as a Google Drive download; the project site lists no mass, wheel radius, or hyperparameters — [sites.google.com/view/switching-wpg](https://sites.google.com/view/switching-wpg)
- URDF link masses: base 5.204; per leg hip 0.591, thigh 0.92, calf 0.135862, foot 0.514312730336685, wheel 0.202347074216472; unitree_imu 0.001; sum 14.659 kg — [wheeled_go1.urdf](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/resources/wheeled_go1/meshes/wheeled_go1.urdf)
- URDF per-leg collision cylinders: `radius="0.046" length="0.04"`, `radius="0.049" length="0.0275"`, `radius="0.075" length="0.03"`; MJCF wheel sites `type="sphere" size="0.075"` — [wheeled_go1.urdf](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/resources/wheeled_go1/meshes/wheeled_go1.urdf), [wheeled_go1.xml](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/resources/wheeled_go1/xml/wheeled_go1.xml)
- URDF joint limits: thigh `effort="10.0" lower="-0.686" upper="4.501" velocity="30.1"`, calf `effort="16" lower="-2.818" upper="-0.888" velocity="20.06"`, wheel `continuous, effort="6" velocity="63"` — [wheeled_go1.urdf](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/resources/wheeled_go1/meshes/wheeled_go1.urdf)
- MJCF actuator torque limits: hip and thigh `ctrlrange="-23.7 23.7"`, calf `ctrlrange="-35.5 35.5"`, wheel `ctrlrange="-6 6"` (N·m) — [wheeled_go1.xml](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/resources/wheeled_go1/xml/wheeled_go1.xml)
- Leg geometry in the TG/IK: `UPPER_LEG_LENGTH, LOWER_LEG_LENGTH, HIP_LENGTH = 0.213, 0.213, 0.08` — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Reset pose: `default_joint_pos = [-0.1, 1.08, -2.16, 0] + [0.1, 1.08, -2.16, 0] + ...`, spawn `height=0.3` — [main.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/main.py)
- Timing in sim2sim: `sim_dt: 0.002`, `control_dt: 0.01` (yaml and `__main__`); constructor default `control_dt = 0.02`; the TG phase uses `current_time` = simulator time, not a step counter — [wheeled_legged.yaml](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/config/wheeled_legged.yaml), [main.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/main.py), [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Paper timing: policy and predictive module at 50 Hz in sim and on hardware; sim dt 0.001 s — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)
- Deployment statefulness: `load_policy` composes `adaptation_module.forward(obs_history)` → `latent` and `body.forward(cat(actor_obs, latent))`, both `torch.jit` MLPs; `Policy.reset()` calls `pmtg.reset(index_list=[0], current_time=sim_time)` which zeroes `delta_phi`, `swing_phi`, `is_swing` and records `reset_time` — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py), [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Lineage statefulness: Iscen 2018 — "All the memory is to be provided by the TG" (feed-forward policy, TG phase as the only state) — [ar5iv 1910.02812](https://ar5iv.labs.arxiv.org/html/1910.02812); Lee 2020 — TCN over 100 frames plus four integrated FTG phases, 400 Hz on-board — [arXiv 2010.11251 PDF](https://arxiv.org/pdf/2010.11251); Minitaur mass/leg lengths not stated in Iscen 2018; ANYmal-B/C used by Lee 2020 — [ar5iv 2010.11251](https://ar5iv.labs.arxiv.org/html/2010.11251)

### Inferences
- Wheel radius ≈ 0.075 m: the largest per-leg cylinder (r = 0.075 m, 0.03 m wide) and the 0.075 m contact site are consistent with a tire; the 0.046/0.049 m cylinders are most plausibly the AK80-6 motor housing. Not stated explicitly anywhere.
- The 1.3 kg gap between the URDF (14.66 kg) and the paper (16 kg) is probably battery/electronics not modelled, or a simplified URDF; the simulation policy is therefore trained ~8 % lighter than the hardware if the training URDF matches the sim2sim one.
- Running the released 50 Hz-trained policy at the repo's 100 Hz `control_dt` would halve the time span covered by the 6-frame history and the 2-step action history; the repo does not document which rate the checkpoint expects.

### Gaps
- No source gives the lateral wheel offset d^base, the tire material/friction, or the AK80-6 gear ratio used in Eq. 3.
- Whether the Isaac Gym training URDF equals the sim2sim URDF cannot be verified (training code not released).

---

## Key question 9 — Discrepancies between the paper text and the public repository (consolidated)

### Takeaway
The public checkpoint is a fixed-trot PMTG variant without nominal wheel velocity, with a 20-d action (paper says 22), a 14-d gait state (paper says 18 incl. nominal wheel velocities), an 83-d observation with a history-latent instead of explicit z_t, decoded 16-d actions in the action history, wheel PD (Kp 0, Kd 2) instead of PID, and sim2sim timings of 2 ms / 10 ms instead of the paper's 1 ms / 20 ms.

### Cited Findings
- Action dimension: paper "a_{t−1}, a_{t−2} ∈ R²²" while its own action list sums to 4 + 12 + 4 = 20 — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723); repo `num_actions = 20` and decode slices `[0:4]`, `[4:16]`, `[16:20]` — [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py), [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)
- Gait-state vector: paper p_t ∈ R¹⁸ including v_n^wheel — [arXiv 2601.10723 PDF](https://arxiv.org/pdf/2601.10723); repo 14-d without wheel velocities — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Nominal wheel velocity (paper Eq. 3) is absent in the repo: wheel command = `policy_outputs[:,16:20] * 5.0` — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)
- Gait switching / power prediction network (paper Sec. III-B) is absent: `gait_type = "trot"`, `set_gait` applies fixed trot values, `"hybrid"` is a TODO; the checkpoint directory is named `runs/PMTG_flat/Dec06` — [config](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy_config/my_legged_robot_config.py), [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py), [main.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/main.py)
- Estimated states: paper z_t = (v_xy, h) ∈ R³ appended to o_t — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723); repo appends an `adaptation_module` latent computed from the 6×83 history and has no explicit v_xy/h in the 83-d vector — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)
- Wheel control: paper PID — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723); repo `wheel_kp_kd -> (0, 2.0)` — [policy.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/policy.py)
- Timing: paper sim dt 0.001 s, policy 50 Hz — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723); repo `sim_dt 0.002`, `control_dt 0.01` — [wheeled_legged.yaml](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/config/wheeled_legged.yaml)
- Mass: paper 16 kg vs URDF 14.66 kg (see Key question 8)
- Trot phase vector: paper [0, 0.5, 0, 0.5] (Table I) vs repo `[0, 0.5, 0.5, 0]` in FR, FL, RR, RL order — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723), [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Horizontal swing sweep `−0.05·sin(2πψ)` exists only in the repo — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- The paper's own ablation names a "PMTG [16]" variant: "uses a fixed trotting gait for nominal leg pattern, with the robot's wheel velocities determined by RL policy" — [arXiv 2601.10723 HTML](https://arxiv.org/html/2601.10723)

### Inferences
- The released `PMTG_flat` checkpoint matches the paper's "PMTG" baseline definition (fixed trot, wheel velocity from the policy) more closely than the full method; anyone reproducing the paper from this repo gets the ablation, not the proposed controller.
- Both leg orderings describe the same diagonal trot if the paper's order is FR, FL, RR, RL with pairs (FR,RR)…no: [0,0.5,0,0.5] in FR,FL,RR,RL order would pair FR with RR (lateral pairs, a pace). The repo's [0,0.5,0.5,0] is a proper diagonal trot. The paper's vector is most likely written in FL, FR, RL, RR or similar order; treat the paper's Table I phase ordering as unreliable.

### Gaps
- No training code, reward implementation, or Isaac Gym config is public, so the paper's Table II weights cannot be cross-checked against code.

---

## Key question 10 — Lineage architectures (Iscen 2018, arXiv 2506.20036, arXiv 2109.06409) and open-source reimplementations

### Takeaway
Iscen 2018 defines PMTG as u = u_tg(φ, params) + u_fb with the policy choosing TG frequency/amplitude/height and 8 leg residuals from a 7-d observation; the wheeled paper's `PMTG.py` is a batched PyTorch (Isaac-Gym-style, Huawei-copyright 2023) descendant that fixes frequency and lets the policy add per-leg phase offsets instead. 2506.20036 keeps a PMTG low-level trot policy (15-d: frequency, step length, standing height + 12 foot residuals) under a value-optimising footstep planner; ETG replaces the fixed TG with an RBF-shaped CPG whose control points are evolved in alternation with SAC. The only public PMTG code bases found are PyBullet-era (bullet3 Minitaur envs, PaddleRobotics ETG-RL, javtges/soft_quadruped); no legged_gym/Isaac Gym PMTG reimplementation besides the wheeled sim2sim repo surfaced.

### Cited Findings
- Iscen 2018 core equation: "u = u_tg + u_fb. One interpretation of this equation is that the TG generates possibly sub-optimal actions based on parameters learned by the policy. To improve upon these sub-optimal actions, the policy learns correction terms that are added to the output or learns to suppress u_tg if needed. A different, yet important, interpretation is that the policy optimization algorithm can use the TG as a memory unit." — [arXiv 1910.02812 PDF](https://arxiv.org/pdf/1910.02812)
- Iscen 2018 TG (Appendix): "φ_t = φ_{t−1} + 2π f_tg Δt mod 2π" (Eq. 1); "u_tg = [S(t); E(t)] = [C_s + α_tg cos(t'); h_tg + A_e sin(t') + θ cos(t')]" (Eq. 2); "C_s defines the center for the swing DOF... h_tg defines the center for the extension DOF... corresponds to the walking height... α_tg defines the amplitude of the swing signal... size of a stride... A_e defines the amplitude of the extension during swing phase... ground clearance... θ defines the extension difference between when the leg is at the end of the swing and when the leg is at end of the stance"; per-leg "φ_leg = φ_t + Δφ_leg mod 2π" with Δφ_leg "defined by the selected gait (i.e. walking vs bounding)" — [arXiv 1910.02812 PDF](https://arxiv.org/pdf/1910.02812)
- Iscen 2018 results: "Without PMTG both algorithms fail to achieve the optimal reward levels"; "The open loop (TG only) bounding gait fails immediately"; "For walking gaits, the TG alone does not provide forward motion, but the robot does not immediately fall" — [arXiv 1910.02812 PDF](https://arxiv.org/pdf/1910.02812)
- Iscen 2018 original code location: Minitaur envs in bullet3 (`examples/pybullet/gym/pybullet_envs/minitaur/envs`) — [bullet3 Minitaur envs](https://github.com/bulletphysics/bullet3/tree/master/examples/pybullet/gym/pybullet_envs/minitaur/envs) (as listed by the review at [oaepublish ir.2022.20](https://www.oaepublish.com/articles/ir.2022.20))
- 2506.20036: "PMTG (Iscen et al.), with foot trajectories from Lee et al."; "We design the TG to output a trotting gait, which means two feet have targets at any given time"; HLP selects footstep targets by "maximising V(s_t) + κ_HD·H" with κ_HD = 50, grid search R = 5 points per axis over ±15 cm in 8-D, then 5 gradient-ascent steps with η = 10⁻⁴; robot Aliengo, simulation only; no PMTG-vs-no-TG ablation — [arXiv 2506.20036 HTML](https://arxiv.org/html/2506.20036)
- ETG: "a novel RL-based approach that contains an evolutionary trajectory generator"; ablation Table II names the fixed-TG variant "TG-RL" and the parameter-space CPG variant "CPG-RL"; "To the best of our knowledge, this is the first learning-based controller to walk a balance beam in the real world"; deployed on "a 12-DoF quadrupedal robot made by Unitree Robotics" (model not named); code "github.com/PaddlePaddle/PaddleRobotics" — [arXiv 2109.06409 PDF](https://arxiv.org/pdf/2109.06409)
- `PMTG.py` provenance header: "SPDX-FileCopyrightText: Copyright (c) 2023, HUAWEI TECHNOLOGIES. All rights reserved. SPDX-License-Identifier: BSD-3-Clause"; the module is written for `num_envs` batched torch tensors (`torch_rand(..., num_envs, ...)`, `device`), i.e., an Isaac-Gym-style vectorised TG — [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Repository license file says MIT in the readme ("This project is licensed under MIT License") while `PMTG.py` carries a BSD-3 header — [readme.md](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/readme.md), [PMTG.py](https://github.com/xu-yang16/wheeled-quadruped-sim2sim/blob/master/sim/policy_manager/PMTG.py)
- Other PMTG-style public code found: `javtges/soft_quadruped` (PyBullet PMTG with per-leg phase offsets) — [GitHub](https://github.com/javtges/soft_quadruped); `moribots/spot_mini_mini` (Bezier gait modulation, PMTG-inspired) — [arXiv 2010.12070](https://arxiv.org/pdf/2010.12070); PM-FSM (replaces TG with a contact-aware FSM) — [arXiv 2109.12696](https://arxiv.org/abs/2109.12696)
- Web searches for "PMTrajectoryGenerator" and for a Huawei PMTG/legged_gym repository returned no matching repository — [search 1](https://github.com/leggedrobotics/legged_gym) (only base legged_gym hits), [search 2](https://arxiv.org/pdf/2211.00458) (CPG-RL and ETG-RL citations only)

### Inferences
- The lineage trend is: Iscen 2018 (policy sets frequency, amplitude, height; residuals in joint/leg space) → Lee 2020 (fixed Hermite z-curve, policy sets per-leg frequency offsets + Cartesian residuals) → wheeled 2026 (fixed frequency and duty from a gait library, policy sets per-leg phase offsets + Cartesian residuals + wheel residuals). Each step removes a degree of freedom from the policy's control of timing and moves it into a designed library.
- The Huawei copyright on `PMTG.py` plus the ETG-RL paper's Huawei affiliation suggests a shared internal code lineage, but no public repository confirms this.

### Gaps
- No open-source Isaac Gym/legged_gym training implementation of PMTG was found; the wheeled sim2sim repo is inference-only.
- Minitaur TG parameter bounds (frequency, amplitude, height ranges) and β are not printed in Iscen 2018.
- The ETG paper's numeric TG/ES settings live only in the PaddleRobotics code, which was not fetched.
