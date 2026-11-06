# Wheeled-legged hybrid locomotion (RL + MPC): controllers, rewards, top speeds vs the wheel rolling limit

Scope: RL (and, for context, MPC/TO) controllers for wheeled-legged quadrupeds and bipeds where legs step while wheels roll; speeds relative to the wheels' own rolling limit (body speed vs wheel angular speed x radius). Research date: 2026-11-06. arXiv 2601.10723 (Yang et al., energy-efficient omnidirectional wheeled quadruped) is covered by another researcher and is only cross-referenced here.

Headline answer (details and sources in the sections below): **No paper, repo, video or spec sheet found in this search shows a wheeled quadruped whose body speed exceeded its wheel no-load rim speed (omega_max x r) by stepping, bounding or galloping. The three best-documented platforms all top out below their rim speed: ANYmal-on-wheels 5.0 m/s peak vs 6.3 m/s rim limit (RL, Lee et al. 2024); Unitree B2-W 15 km/h = 4.17 m/s official max vs ~5.6 m/s rim speed computed from the 50 rad/s / 225 mm spec; PAW (McGill) bounded at 0.81-0.99 m/s vs 2.0 m/s rolling.** In every RL work found, stepping at speed was either emergent on slopes/stairs (ANYmal), a thermal-load-sharing behaviour at 1.0 m/s (Go2-W), or absent; no reward term anywhere rewards stance-leg retraction or wheel air time, and most configs penalise wheel spin in the air.

---

## KQ1. Lee, Bjelonic et al. 2024, "Learning robust autonomous navigation and locomotion for wheeled-legged robots" (Science Robotics 9(89), eadi9641; arXiv 2405.01792)

### Takeaway
A 16-action (12 leg joint position targets + 4 wheel velocity targets) PPO teacher-student policy with NO clock/CPG; hybrid walking-driving is emergent. Peak 5.0 m/s on flat ground against a stated hardware limit of 6.3 m/s (= 45 rad/s x 0.14 m); the robot "mostly drove on flat terrain" with legs "relatively static", and stepping "emerged only on steep slopes with command speeds over 0.5 m/s". Speed is therefore wheel-limited and never exceeds the rolling limit.

### Cited Findings
**Robot**
- Wheel radius 0.14 m; max joint speed 45 rad/s; 16 actuated DoF (12 leg joints + 4 wheels); leg joints simulated by an actuator network trained on SEA torque measurements; "Wheel actuators are pseudo-direct drives and we do not have access to accurate torque measurements" (a map from velocity command + velocity history to motor current is learned instead); sensors: three LiDARs, front RGB stereo camera, IMU, joint encoders — [arXiv 2405.01792 HTML](https://arxiv.org/html/2405.01792v1)
- Total mass is not stated; the paper only says the wheeled robot is "heavier (≈12 kg)" than the legged ANYmal baseline in the COT comparison (ambiguous whether this is the difference or something else) — [arXiv 2405.01792 HTML](https://arxiv.org/html/2405.01792v1)

**Action interface**
- "joint position commands (12 joints) and wheel velocity commands (4)" sent to each actuator's PD controller; low-level controller (LLC) at 50 Hz, high-level navigation controller (HLC) at 10 Hz; action scaling and PD gains are not stated; the CPG from their earlier work was removed from the action space — [arXiv 2405.01792 HTML](https://arxiv.org/html/2405.01792v1)

**Observations**
- Deployed LLC (student): sequences of IMU linear acceleration and angular velocity, joint angles and velocities, height samples in a circular pattern around the wheels, 3-dim command (base horizontal velocity + yaw rate); IMU/encoders used directly, no state estimator; GRU encoder — [arXiv 2405.01792 HTML](https://arxiv.org/html/2405.01792v1)
- Teacher privileged obs: noiseless joint states, foot contact state, terrain normal at each foot, foot contact force, robot velocity, gravity vector in base frame, friction constants C1 and C2 — [arXiv 2405.01792 HTML](https://arxiv.org/html/2405.01792v1)
- HLC obs: height scan (3 m forward, 1.5 m other directions) + two earlier scans at 0.1 s and 0.2 s, LLC hidden state, 20 past positions at 0.5 m intervals with visit times, two waypoints, three previous HLC outputs — [arXiv 2405.01792 HTML](https://arxiv.org/html/2405.01792v1)

**Reward table (low-level locomotion reward r_l + regularisation r_r, from the arXiv supplementary; coefficients as given)**
- Linear velocity tracking: exp(−2‖v_xy − v_des‖²) plus a v_des·v_xy term; if ‖command‖ < 0.05 it becomes 2.0·exp(−2‖v_xy‖²) — [arXiv 2405.01792 HTML (suppl.)](https://arxiv.org/html/2405.01792v1)
- Yaw velocity tracking: exp(−2(ω_z − ω_des)²) — same source
- Base motion penalty: −1.25·v_z² − 0.4·|ω_x| − 0.4·|ω_y| — same source
- Orientation penalty: arccos(R_b(3,3))² — same source
- Base height penalty: max(0, |h_base − 0.55| − 0.05) (target 0.55 m, 0.05 m dead band) — same source
- Joint torque penalty: −Σ‖τ_i‖² — same source
- Joint velocity/acceleration penalty: −c_k Σ_{i=1..12}(q̇_i² + 0.01·q̈_i²) — applied to the 12 LEG joints only (c_k not given) — same source
- Target-position smoothness: −c_k Σ_{i=1..12}[(Δq_t)² + (Δ²q_t)²] (first and second finite differences of joint targets) — same source
- Knee soft joint-limit: −(q_i − q_th)² when q_i exceeds threshold, knees only (threshold not given) — same source
- Body contact penalty: −|I_c,body \ I_c,wheel| (contacts on anything other than wheels) — same source
- High-level rewards: goal reward 1.0 within 0.75 m of waypoint; dense reward = projected velocity toward waypoint clipped to [0, v_thres]/v_thres with v_thres = 0.5; exploration cost −n_buf when within 1.0 m of a buffered position; HLC trained on r_h + w_l·(r_l + r_r), w_l "constant scale" with value not given — [arXiv 2405.01792 HTML](https://arxiv.org/html/2405.01792v1)
- Note: NO foot/wheel air-time term, NO wheel-slip term, NO wheel-velocity penalty, NO gait/clock term appears in the extracted reward list — [arXiv 2405.01792 HTML](https://arxiv.org/html/2405.01792v1)

**Gait structure / when legs step**
- Gait switching is learned "without handcrafted heuristics like CPG or predefined gait sequences"; no clock, phase or CPG — [arXiv 2405.01792 HTML](https://arxiv.org/html/2405.01792v1)
- Observed: robot "mostly drove on flat terrain"; driving mode "evenly distributes weight across all four legs, keeping leg joints relatively static"; "During driving, joint actuators contributed almost zero mechanical COT (≈0.01)"; creeping + driving over a large discrete obstacle; trotting on stairs and steep hills; wheels used as active suspension on bumpy terrain — same source
- Stepping behaviour "emerged only on steep slopes with command speeds over 0.5 m/s" — same source

**Speeds**
- "our controller reached the peak speed of 5.0 m/s on flat terrain" — [arXiv 2405.01792 HTML](https://arxiv.org/html/2405.01792v1)
- "The hardware limit allows for a maximum speed of 6.3 m/s, which is determined by the maximum joint speed" (45 rad/s x 0.14 m); elsewhere the Discussion says "Our robot hardware is capable of locomotion up to 6.2 m/s, but we couldn't demonstrate the maximum speed" (6.2 vs 6.3 inconsistency is in the paper) — same source
- LLC command ranges: "Linear x velocity is uniformly sampled from [-2.5, 2.5] m/s, y velocity from [-1.2, 1.2] m/s", yaw rate [−1.5, 1.5] rad/s; HLC command bounds v_x ∈ [−1.0, 2.0] m/s, v_y ∈ [−0.75, 0.75] m/s, ω_z ∈ [−1.25, 1.25] rad/s — same source
- 8.3 km mission: "average speed of 1.68 m/s with a mechanical COT of 0.16"; "three times the speed with a 53% lower COT" vs legged ANYmal; wheels exerted "approximately 1.2 times the total mechanical power while achieving an average locomotion speed 3.4 times higher" — same source
- Joystick experiments "up to 2 m/s"; tracking error 0.24 m/s (ours) vs 0.45 m/s (baseline) — same source

**Training budget / sim-to-real**
- PPO; LLC teacher hyperparameters: γ 0.99, KL target 0.01, clip 0.2, entropy 0.001, episode 10 s, dt 0.02 s, batch 500,000, 20 minibatches, 4 epochs, adaptive LR (Rudin et al.); HLC: γ 0.991, episode 15 s, dt 0.1 s, batch 150,000, 10 minibatches, 5 epochs — [arXiv 2405.01792 HTML (suppl.)](https://arxiv.org/html/2405.01792v1)
- Number of environments, iterations, wall-clock time, GPU and simulator name are NOT stated in the arXiv HTML ("custom-built simulation environment") — same source
- Teacher-student (privileged learning), student GRU; randomised friction constants C1, C2, dynamic obstacles (0.1-0.5 m/s), sensor noise and IMU bias; terrain parameters selected with Lee et al.'s parameter filtering; Wave-Function-Collapse procedural terrain; dense-to-sparse reward schedule — same source
- Validated in kilometre-scale missions in Zurich and Seville — [arXiv 2405.01792 abstract](https://arxiv.org/abs/2405.01792)

### Inferences
- 5.0 m/s peak / 6.3 m/s rim limit = 79% of the rolling limit; the controller never left the pure-rolling regime at top speed (legs static), so this work provides no evidence of leg-propelled speed beyond rolling. [inference]
- The reward structure actively discourages leg motion at speed (leg joint velocity/acceleration and target-smoothness penalties on the 12 leg joints, body-contact penalty) and has no air-time or gait term, which is consistent with stepping emerging only where rolling fails (steep slopes, stairs). [inference]

### Gaps
- Exact reward coefficients c_k, w_l, PD gains, env count, iterations and GPU are not in the arXiv text; the Science Robotics supplementary PDF (not fetched) may contain them.
- Total robot mass not stated in the arXiv text.

---

## KQ2. Bjelonic et al. MPC/TO line: "Keep Rollin'" (RA-L 2019, arXiv 1809.03557), "Rolling in the Deep" (RA-L 2020, arXiv 1909.07193), "Whole-Body MPC and Online Gait Sequence Generation" (IROS 2021, arXiv 2010.06322)

### Takeaway
Gait sequences went from a fixed gait library (2019-2020: driving, hybrid walk/pace/trot/running-trot) to an online "kinematic leg utility" that lifts a leg only when its reach utility drops below a threshold (2021). Reported ANYmal-on-wheels speeds: 4 m/s pure driving (Keep Rollin'), 2 m/s hybrid trot (Rolling in the Deep), 2.5 m/s "maximum reliable speed" of the whole-body MPC. None of these papers claims stepping increases top speed; pure driving is the high-speed mode.

### Cited Findings
**Keep Rollin' (2019)**
- ANYmal "fully torque-controlled including the non-steerable wheels attached to its legs"; 16 joints; no mass/wheel-radius numbers given (radius appears only as symbol r₀) — [ar5iv 1809.03557](https://ar5iv.labs.arxiv.org/html/1809.03557)
- Speeds: driving over inclines 0.7 m/s; driving down a step/stair 1 m/s; flat driving 2 m/s at COT 0.1 (mechanical power 63.64 W); maximum 4 m/s, which "broke ANYmal's maximum speed record of 1.5 m/s" — [ar5iv 1809.03557](https://ar5iv.labs.arxiv.org/html/1809.03557)
- Gait: contact scheduler draws on a "gait pattern library" with predefined lift-off/touch-down timing per leg; "driving" is the pattern with no lift-off events; no runtime gait-selection rule given — same source
- COT 83% lower than trotting, 17% lower than skating on passive wheels; ZMP optimiser 100-200 Hz, whole-body controller 400 Hz — same source
- Does not claim stepping gaits are faster than driving; no wheel speed limit stated — same source

**Rolling in the Deep (2020)**
- Gait library (Table I, horizon t_f): Driving 1.7 s, Hybrid walk 2.0 s, Hybrid pace 0.95 s, Hybrid trot 0.85 s, Hybrid running trot 0.64 s; gait pattern fixed, switching between driving and hybrid gaits manual in the video, automatic switching listed as future work — [arXiv 1909.07193 HTML](https://arxiv.org/html/1909.07193v3)
- "hybrid trotting at the speed of 2 m/s" on flat terrain, COT 0.2 (156 W mechanical), about twice the COT of pure driving at the same speed; 42% lower than traditional trotting; DARPA Tunnel Circuit average 0.5 m/s (more than double legged ANYmal) — same source
- Steps up to 20% of leg length; whole-body controller 400 Hz loop; TO solver times 0.14-0.81 ms per wheel, 1.88-14.83 ms for the base — same source
- Does not claim stepping while driving increases speed; no wheel speed limit stated — same source

**Whole-Body MPC + online gait sequence generation (2021)**
- Kinematic leg utility (Eq. 7): u_i(t) = 1 − sqrt((π_∥(r̃_Ei)/λ_∥)² + (π_⊥(r̃_Ei)/λ_⊥)²), an ellipse with separate decay along (λ_∥) and lateral to (λ_⊥) the rolling direction, half-axes set by kinematic reach; threshold ū ∈ [0,1] left symbolic — [arXiv 2010.06322 HTML](https://arxiv.org/html/2010.06322v2)
- Three-layer algorithm: (1) compute u_i(t) for all legs over horizon T; (2) at the time t* when u_i < ū, give the lowest-utility legs a swing phase of constant duration; (3) add the swing only if neighbouring legs are not swinging, otherwise postpone — this restricts gaits to pure driving, hybrid static and hybrid trotting — same source
- MPC: state x ∈ R^(12+n_j) (torso Euler angles, position, COM angular rate, COM velocity, joint positions), inputs u ∈ R^(3n_e+n_j) (contact forces + joint velocities), quadratic cost l = ½x̃ᵀQx̃ + ½ũᵀRũ; rolling constraint = friction cone + zero velocity perpendicular to rolling direction + zero normal velocity, free along rolling direction; Table I update rate 20-50 Hz (whole-body MPC) vs 100-200 Hz (decomposed) — same source
- Speeds: "maximum reliable speed" 2.5 m/s (whole-body MPC) vs 1.5 m/s (decomposed approach); high grass/steep hills up to 2 m/s; direction changes between 2 and −2 m/s; pure driving COT ≈ 0.1 at 2 m/s; COT reduced "up to 85 %" by gait sequence generation — same source
- Stepping examples: blind 0.20 m step (32% of leg length), 0.175 m stairs (28%), a pacing gait, 0.28 m front-leg jump; "pure-driving phases occur at high speed", trotting/static gaits appear in other phases of the same run — same source
- No statement about wheel speed limits or exceeding rolling speed — same source
- IEEE Spectrum description of the same system: it "transitions seamlessly between rolling and stepping, even mid-stride, based on how much utility the wheeled motion has on a per-leg basis" — [IEEE Spectrum](https://spectrum.ieee.org/wheels-are-better-than-feet-for-legged-robots)
- Related model-based work: Belli et al., "Optimization-Based Quadrupedal Hybrid Wheeled-Legged Locomotion" (Humanoids 2020, arXiv 2107.07507) treats hybrid locomotion as "simultaneous and coordinate use of legs and wheels" with the constraint that wheeled feet "can just push on the ground and not pull it"; no speeds on the abstract page — [arXiv 2107.07507](https://arxiv.org/abs/2107.07507)

### Inferences
- Across the ETH MPC line the fastest mode is always pure driving (4 m/s record in Keep Rollin'); hybrid gaits are used for terrain, not speed, and the utility-based generator lifts legs only when reach is exhausted (i.e. at turning/obstacles), not to add propulsion. [inference]
- Wheel radius was not given in the MPC papers, but the same ANYmal-on-wheels hardware is reported at 0.14 m in Lee et al. 2024, so the 4 m/s Keep Rollin' record corresponds to roughly 29 rad/s, well inside the 45 rad/s joint limit quoted in 2024 (if the wheel actuators were the same). [inference, hardware revisions between 2018 and 2024 unknown]

### Gaps
- Mass, wheel radius and wheel actuator speed/torque are not stated in any of the three MPC papers.
- ETH Research Collection PDFs returned HTTP 429; the arXiv versions were used instead.

---

## KQ3. Unitree B2-W / Go2-W RL works (2024-2026): configs, rewards, wheel action scales and penalties, speeds

### Takeaway
The official `unitree_rl_lab` has NO wheeled training task (only Go2/H1/G1 locomotion; Go2W/B2 appear only as C++ deploy folders). The de-facto B2W/Go2W Isaac Lab configs live in `fan-ziqi/robot_lab` (`config/wheeled/unitree_b2w`, `unitree_go2w`): hip scale 0.125, other leg joints 0.25, wheel velocity scale 5.0, no air-time reward, `wheel_vel_penalty` present but weight 0, `feet_contact_without_cmd` +0.1, default command range ±1.0 m/s. No B2-W/Go2-W paper reports an RL running speed above 2.23 m/s (racing, wheels-only); the Unitree B2-W spec is 15 km/h with 50 rad/s / 225 mm wheels.

### Cited Findings
**Unitree specs**
- B2-W official: "≈85kg Total weight (battery included)", wheel diameter "225mm", "Maximum speed 15km/h [1]" with footnote "[1] realized in special configurations, in practice there is a speed limit for security purposes", "Maximum wheel speed 50rad/s", "Maximum wheel torque 40N.m"; no statement about hybrid walking/wheeling, jumping or running — [Unitree B2-W page](https://www.unitree.com/mobile/b2-w/)
- Unitree B2 (legged) is marketed as running at 6 m/s — [Unitree shop](https://shop.unitree.com/products/unitree-b2) (search snippet)
- Go2-W official: weight about 18 kg with battery, "Speed 0~2.5m/s", 7-inch pneumatic tyres, max joint torque about 45 N·m, max climb/drop height <70 cm, max climb angle 35° — [Unitree Go2-W page](https://www.unitree.com/mobile/go2-w/) (search snippet); reseller lists tyre outer diameter 178 mm, width 50 mm — [Top3DShop](https://top3dshop.com/product/unitree-go2-w-wheeled-quadruped-robot) (reseller, not official)
- Third-party listings quoting 20 km/h, 57 rad/s and 50 N·m for B2-W appear to be older/pre-release figures and conflict with the official page — [search summary](https://top3dshop.com/product/unitree-b2-w-quadruped-robot)

**unitree_rl_lab (official)**
- Repository tree contains task configs only under `tasks/locomotion/robots/{g1/29dof, go2, h1}` and `tasks/mimic/robots/g1_29dof/*`; `go2w` and `b2` exist only as `deploy/robots/go2w` and `deploy/robots/b2` (C++ deployment); no path contains "b2w" or "wheel" — [GitHub tree API, unitreerobotics/unitree_rl_lab](https://api.github.com/repos/unitreerobotics/unitree_rl_lab/git/trees/main?recursive=1)

**fan-ziqi/robot_lab B2W and Go2W configs (verbatim from source)**
- Paths: `source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/unitree_b2w/rough_env_cfg.py` and `.../unitree_go2w/rough_env_cfg.py` (plus `flat_env_cfg.py`); env names `RobotLab-Isaac-Velocity-Rough-Unitree-B2W-v0` / `...-Go2W-v0` — [robot_lab B2W cfg](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/unitree_b2w/rough_env_cfg.py), [robot_lab README](https://github.com/fan-ziqi/robot_lab)
- Actions: `joint_pos` = `JointPositionActionCfg(..., scale=0.25, use_default_offset=True)` on the 12 leg joints, then overridden to `{".*_hip_joint": 0.125, "^(?!.*_hip_joint).*": 0.25}`; `joint_vel` = `JointVelocityActionCfg(..., scale=5.0, use_default_offset=True)` on the 4 wheel joints `FR/FL/RR/RL_foot_joint`; clips (−100, 100) — [robot_lab B2W cfg](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/unitree_b2w/rough_env_cfg.py) (identical in Go2W)
- Observations: `joint_pos.func = mdp.joint_pos_rel_without_wheel` (wheel joint angles removed), `base_lin_vel = None` and `height_scan = None` for the policy (critic keeps them), scales `base_ang_vel 0.25`, `joint_vel 0.05`; base policy obs list in `velocity_env_cfg.py`: base_lin_vel, base_ang_vel, projected_gravity, velocity_commands, joint_pos, joint_vel, actions, height_scan, uniform noise ±0.1 / ±0.2 / ±0.05 / ±0.01 / ±1.5 / ±0.1, no history — [robot_lab B2W cfg](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/unitree_b2w/rough_env_cfg.py), [velocity_env_cfg.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)
- Reward weights, B2W (Go2W in brackets where different): `lin_vel_z_l2 −2.0`; `ang_vel_xy_l2 −0.05`; `flat_orientation_l2 0`; `base_height_l2 0` (target 0.60 [0.40]); `joint_torques_l2 −1e-5 [−2.5e-5]` (legs); `joint_torques_wheel_l2 0`; `joint_vel_l2 0`; `joint_vel_wheel_l2 0`; `joint_acc_l2 −1e-7 [−2.5e-7]` (legs); `joint_acc_wheel_l2 −2.5e-10 [−2.5e-9]`; `joint_pos_limits −5.0` (legs); `joint_vel_limits 0` (wheels); `joint_power −1e-5 [−2e-5]` (legs); `stand_still −2.0`; `joint_pos_penalty −1.0`; `wheel_vel_penalty 0`; `joint_mirror −0.05` (FR↔RL, FL↔RR); `action_rate_l2 −0.01`; `undesired_contacts −1.0` (any non-foot body); `contact_forces −1.5e-4` (feet); `track_lin_vel_xy_exp 3.0`; `track_ang_vel_z_exp 1.5`; `feet_air_time 0` (threshold 0.5); `feet_contact 0`; `feet_contact_without_cmd 0.1`; `feet_stumble 0`; `feet_slide 0`; `feet_height 0`; `feet_height_body 0`; `feet_gait 0`; `upward 3.0 [1.0]`; `is_terminated 0`; zero-weight terms are removed by `disable_zero_weight_rewards()` — [robot_lab B2W cfg](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/unitree_b2w/rough_env_cfg.py), [robot_lab Go2W cfg](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/unitree_go2w/rough_env_cfg.py)
- `wheel_vel_penalty` function (summarised from `mdp/rewards.py`): takes |wheel joint velocities| and per-foot "in air" flags from the contact sensor; if ‖command‖ > command_threshold (0.1) or base xy speed > velocity_threshold (0.5) the penalty is `torch.sum(in_air * joint_vel)` (i.e. it penalises wheels spinning while airborne), otherwise the plain sum of wheel speeds; no wheel radius or slip (ω·r vs ground speed) comparison exists in the file — [robot_lab rewards.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/mdp/rewards.py)
- `feet_contact_without_cmd`: counts first-contact feet, only when ‖command‖ < 0.1, scaled by clamp(−g_z, 0, 0.7)/0.7; `feet_air_time`: Σ(last_air_time − threshold)·first_contact, only when ‖command‖ > 0.1; `feet_slide`: Σ(foot lateral xy velocity · contact), contact = max normal force > 1.0 N; `track_lin_vel_xy_exp` std = sqrt(0.25) — [robot_lab rewards.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/mdp/rewards.py), [velocity_env_cfg.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)
- Commands: default `lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0)`, resample every 10 s; the wheeled configs disable the command-level curriculum (`command_levels_lin_vel = None`) and carry commented-out ranges `(-2.0, 2.0)` for B2W and `(-1.5, 1.5)` for Go2W; episode 20 s, sim dt 0.005 s, decimation 4 (50 Hz policy); terrain `ROUGH_TERRAINS_CFG`; B2W external push force (−30, 30) N, torque (−10, 10) N·m — [robot_lab B2W cfg](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/unitree_b2w/rough_env_cfg.py), [velocity_env_cfg.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)
- robot_lab also ships wheeled configs for DDTRobot TITA and DEEP Robotics M20 under `config/wheeled/` — [robot_lab tree](https://api.github.com/repos/fan-ziqi/robot_lab/git/trees/main?recursive=1)
- Deployment counterpart `fan-ziqi/rl_sar` lists Unitree-B2W with robot_lab pre-trained policy, Gazebo and MuJoCo verified, real hardware not marked — [rl_sar](https://github.com/fan-ziqi/rl_sar) (search snippet)

**FLORES (Song et al., RA-L 2026, arXiv 2507.22345) — custom robot, B2W used as comparison platform**
- Own design (front hip-roll replaced by hip-yaw), 16 DoF, Motorevo BLDC with 10:1 planetary reducers, 32 N·m hip/knee, 8 N·m wheel motors, EtherCAT; mass and wheel radius not stated — [arXiv 2507.22345 HTML](https://arxiv.org/html/2507.22345v2)
- Action: 12-dim leg offsets q_des = q_default + k·a (k not given) + 4 wheel velocities; policy 50 Hz; obs 689-dim = 53 current + 12 history steps, each: base ang vel (3), gravity (3), command (3), joint position errors excluding wheels (12), joint velocities (16), previous action (16) — same source
- Rewards (weights): tracking lin vel 8.0 (exp, σ1); tracking ang vel 4.0; z lin vel² −0.1; xy ang vel² −0.05; orientation −1.0; base height 2.0 (exp); static pose 5.0 (indicator-gated); dynamic pose 1.0; joint acc² −2.5e-7; joint power −5e-5; torques² −5e-5; action rate −0.01; smoothness −0.01; "no wheel-slip, wheel-velocity, wheel air-time, contact, or hip-yaw-specific reward terms" — same source
- No gait clock; stair climbing triggered by a detected stumble then back to driving; speeds tested 0.5-1.5 m/s straight-line, 0.4 m/s turning, 0.5 m/s lateral; no maximum speed given — same source
- Isaac Gym, 4096 envs, ~18 h on one A100; HIM (Hybrid Internal Model) + PPO; MuJoCo intermediate validation; ROS2 on Intel i7-1165G7; randomised motor strength, PD gains, pushes, observation delay — same source

**Learning to Recover (Deng et al., arXiv 2506.05516) — Go2-W + KYON, fall recovery (not locomotion)**
- Action: joint target = s_p·a_p + q_default; wheel target = s_v·a_v + q_v; "The authors chose s_v < 1.0 because values above 1.0 caused wheel oscillations" (values not given); 50 Hz; action noise σ 0.02 — [arXiv 2506.05516 HTML](https://arxiv.org/html/2506.05516v2)
- Rewards (scale): stand joint position exp(−Σ(q*−q)²/(σ_p·N_j)) 42; base height exp(−max(h*−h_b,0)²/σ_h) 120; base orientation (g_b − e_z)² 50; body collision Σ‖λ_b‖² −5e-2; action rate Σ(a[t]−a[t−1])² −1e-2 (wheel actions excluded); joint velocity Σq̇² −2e-2; torques Στ² −2.5e-5; acceleration Σq̈² −2.5e-7; wheel velocity Σq̇_k² −2e-2 (kept outside the curriculum weight, Eq. 4); no wheel-slip term — same source
- Go2-W max joint velocity 20.3 rad/s, max joint torque ~23.7 N·m (calf 35.55 N·m); dynamic shaping ed = ((a·t)/T)^k with a = T/2, k = 3; Isaac Sim/Isaac Lab, asymmetric PPO, lr 0.001, γ 0.99, 5 s episodes; base mass ±5 kg, friction [0.7, 1.3]; zero-shot on Go2W; no locomotion speeds — same source
- Wheel-leg coordination reduced average joint torque 15.85% (KYON) and 26.24% (Go2-W) — same source

**Long-Distance Real-World Navigation of Go2-W (arXiv 2606.21387) — the clearest "stepping while rolling at speed" RL example**
- Go2-W: 22 kg, 0.7 x 0.5 x 0.7 m, wheel diameter 18 cm, battery 29.6 V 15 Ah, 16 DoF — [arXiv 2606.21387 HTML](https://arxiv.org/html/2606.21387)
- Actions: 16 (leg position targets + wheel velocity targets); action scale 0.25 for all policies; wheel speed scale 4.0 (stance and rough), 6.0 (flat); Kp 50 (stance/rough), 40 (flat), Kd 1.0; control period 0.02 s — same source
- Observations: base 57 dims (joint pos 16, joint vel 16, body ang vel 3, projected gravity 3, command 3, previous actions 16); rough policy 114 (+1 past step); flat policy 171 (+two EMA filters, τ = 0.029 s and 0.144 s); privileged: terrain heights (374), body lin vel (3), friction, mass, action latency — same source
- Rewards (rough / flat): tracking_lin_vel_var 1.0 / 2.0; tracking_ang_vel 0.5 / 1.0; action_rate −0.01 / −0.015; ang_vel_xy −0.05 / −0.05; collision −1.0 / −1.0; dof_acc −2.5e-7 / −5e-7; dof_pos_limits −10.0 / −10.0; leg_effort_std −0.01 / −0.03 (Eq. 2); lin_vel_z −2.0 / −2.0; orientation 0 / −1.0; slip −0.1 / 0; torque_limits −0.01 / 0; action_curvature −0.1 / −0.5 (Eq. 5); no wheel-velocity, air-time or stepping reward — same source
- Gait: flat policy shows "periodic foot lifting combined with wheel rotation" at 1.0 m/s, attributed to the EMA inputs plus reward changes (higher tracking weight, higher torque/action-change penalties), adopted to reduce hip-joint heating; rough policy is primarily wheel rolling with all four wheels in contact; no gait clock — same source
- Speeds: training commands ±1.0 m/s forward (flat), ±0.6 m/s (rough); heat tests and the ~2.8 km Tsukuba Challenge 2025 runs at 1.0 m/s; no maximum speed stated — same source
- Training: extended Legged Gym; 4,000 (stance), 40,000 (rough), 20,000 (flat) iterations; episodes 10 s / 40 s; PPO asymmetric actor-critic; env count/GPU not given — same source
- Sim-to-real: manufacturer controller overheated and shut down at 34 min (84 °C); flat policy ran 51 min plateauing near 60 °C; rough policy climbed a 24 cm single step and 13 cm stairs; six ~1 h autonomous runs completed, two needed human intervention — same source

**MUJICA (arXiv 2605.13058) — Go2-W multi-skill**
- Leg actions = angular offsets from default posture; wheel actions = desired motor velocity; PD to torque; 50 Hz policy, 200 Hz physics; obs: base ang vel, projected gravity, commands, joint pos/vel, previous action, skill indicator ζ; GRU over H = 6 frames; privileged critic adds base lin vel, collision flags, wheel-ground distances, height — [arXiv 2605.13058 HTML](https://arxiv.org/html/2605.13058)
- Rewards listed without weights: lin vel tracking exp(−‖cmd − v‖²/σ²); yaw-rate tracking; gravity alignment; pose error to standing (tilt-gated); DC-motor violation count over 16 joints; thigh/calf collisions; no wheel slip/velocity/air-time terms in the text — same source
- Skills: omnidirectional moving, high-platform climbing (80 cm outdoor, 1 m indoor), fall recovery; no jumping/bounding skill trained; only speed figure is a 1 m/s success criterion; RTX 4090, 4096 envs, IsaacLab, 30,000 iterations low-level + 10,000 selector; zero-shot on Jetson Orin NX — same source

**ATRos (arXiv 2510.09980) — Go2W EDU, energy-efficient agile locomotion**
- 16 DoF; leg action q_des = k_l·a_leg + q_ref, wheel action k_w·a_wheel = target velocity (k_l, k_w not given); 50 Hz; obs s_t = [c_t, ω_t, g_t, q_t, q̇_t, a_{t−1}] = 57 dims — [arXiv 2510.09980 HTML](https://arxiv.org/html/2510.09980)
- Reward: only Eq. 3 weighted sum; "adopt[s] the reward structure in [11]" plus "additionally design[s] wheel-related reward functions" — no terms or weights given; "Without giving predefined gait patterns"; Isaac Gym, 4096 envs, 100-step rollouts, "several thousand iterations", 200 height-field terrains; rolls on grass, descends stairs on wheels, ascends with combined wheel-leg; no speed in m/s, no flight/bounding — same source

**Go2-W autonomous racing (arXiv 2606.26313) — wheels-only at speed**
- Go2-W total mass 15.0 kg (as modelled), CG height 0.40 m, track 0.55 m; 16-dim action (12 leg position targets + 4 wheel velocity targets, Eq. 16), scales not stated; 53-dim obs (body lin/ang vel, MPC command [a_x, M_ψ, M_θ], 12 leg positions, 16 motor velocities, 16 previous actions) — [arXiv 2606.26313 HTML](https://arxiv.org/html/2606.26313v1)
- Rewards (Table 3): longitudinal acceleration tracking +3.0; yaw moment tracking +1.5; roll moment tracking +1.5; upright +1.0; vertical base velocity −2.0; roll/pitch rate −0.05; leg torques L2 −2.5e-5; leg joint power −2.0e-5; diagonal leg symmetry −0.05; action rate −0.01; non-foot body contact −12.0; foot contact force magnitude −1.5e-4; text says loss of wheel-ground contact is penalised; assumes "All four wheels remain in contact with the ground at all times" — same source
- Speeds: MPC bound v_max 3.0 m/s; measured peak 2.23 m/s (roll ON) / 2.11 m/s (roll OFF); mean ~1.47 m/s; fastest lap 10.01 s; notes Go2-W's default mode combines driving with stepping but this architecture constrains it to wheel contact — same source
- 4096 envs, PPO+GAE, Isaac Lab + robot_lab; DR: friction U(0.3,1.0), base mass offset U(−1,3) kg, stiffness/damping scale U(0.5,2.0), pushes ±0.5 m/s; RL 50 Hz, MPC 10 Hz, firmware 500 Hz — same source

**UniLab (arXiv 2605.30313) — Go2W joystick envs (benchmark, not a locomotion paper)**
- Action 14-dim: 12 leg joints action_scale 0.5 + "2 wheel joints" wheel_action_scale 10.0; legs Kp 50 / Kd 1.5 (flat) or Kp 35 / Kd 0.5 (rough); wheels velocity control Kd 0.5; 53-dim actor obs; command range (0,0,−1)…(1,0,1) flat, ±1 rough (units not given) — [arXiv 2605.30313 HTML](https://arxiv.org/html/2605.30313)
- Rough rewards: lin vel tracking 3.0; yaw tracking 1.5; vertical vel −2.0; roll/pitch rate −0.05; torques −2.5e-5; joint acc −2.5e-7; wheel-joint acc −2.5e-9; joint pos limits −5.0; joint power −2e-5; action rate −0.01; stand still −2.0; hip position −2.0; joint position penalty −1.0; joint mirror −0.05; upward 1.0 (this is the robot_lab Go2W table reproduced); flat adds base height −100 (target 0.4 m), orientation −2.0, alive 0.5; no wheel velocity/slip/air-time terms; 2048 envs, 5000 iterations (rough) — same source

**DEEP Robotics M20 reflexive obstacle evasion (arXiv 2604.23761)**
- Whole-body commands "wheel velocities and joint positions"; task reward R_succ = 5, R_fail = −10, λ_fp = 0.10, d_safe = 0.15 m; regularisation k_track 0.50, k_smooth 0.05, k_power 1e-4; no wheel slip/velocity/air-time/jump terms — [arXiv 2604.23761 HTML](https://arxiv.org/html/2604.23761)
- Fig. 5 shows "lateral jumping within the stepping mode (a, b) and forward leaping within the rolling mode (c, d)"; cruise speed in evade tests 0.2 m/s; expert accelerations up to 5.5 m/s²; Isaac Lab, 4096 envs, 2000 iterations; 75 real trials, 71% success — same source

**Heavy wheeled-legged robot (Hou et al., J Intell Robot Syst 112:92, 2026)**
- RL controller on a wheeled-legged robot "weighing over 340 kg" (LEVA-class platform cited), "heuristic reward structure", privileged-learning state estimator, "maximum measured speed of 3.80 m/s achieved in outdoor tests" on gobi, gravel, meadow, wetland — [Springer abstract via search](https://link.springer.com/article/10.1007/s10846-026-02423-8) (full text not accessible: Springer IdP redirect)

**Blog/tutorial (not peer-reviewed)**
- A Dec 2025 workshop blog on robot_lab Go2-W training lists 16-D actions (legs ±0.25 rad, wheels ±2.5 "m/s"), rewards velocity tracking +1.0, ang vel +0.5, jerk 0.1, energy −0.01, vertical vel −2.0, roll/pitch −0.05, slip penalty −0.5, mode switching −0.1, and a stand→roll→walk→hybrid curriculum (0-200 / 200-600 / 600-1000 / 1000-1800 iterations); internally inconsistent dimensions; no speed — [isprout blog](https://isprout.com/posts/2025-12-18-isaac-workshop-part3/index.html)

**Earlier ETH RL on ANYmal-wheels (context)**
- Lee, Bjelonic, Hutter, "Control of Wheeled-Legged Quadrupeds Using Deep RL", CLAWAR 2022, pp. 119-127: model-free RL with full dynamics and random disturbances, "preliminary results" — [Springer](https://link.springer.com/content/pdf/10.1007/978-3-031-15226-9_14.pdf) (paywalled; abstract only)
- Chamorro et al., blind stair climbing RL (arXiv 2402.06143): wheel actions are target angular velocities, joint actions goal positions; task rewards position 10.0, position bias 1.0, stall penalty 1.0 (speed < 0.1 m/s and > 0.5 m from goal), face-goal 0.1; "feet air time" and joint-acceleration shaping mentioned without weights; stepping emergent — ANYmal-on-wheels "learns to mostly use its wheels to locomote and to step when it encounters a step", a behaviour that "did not develop without the terrain boolean"; 4096 envs, Isaac Gym, ~5k iterations on a DGX A100; ANYmal-wheels not deployed on hardware — [arXiv 2402.06143 HTML](https://arxiv.org/html/2402.06143v1)

### Inferences
- Wheel action scale across repos: robot_lab 5.0 rad/s per unit action (B2W and Go2W), Go2-W long-distance 4.0-6.0, UniLab 10.0, Learning-to-Recover "< 1.0" (different normalisation); with robot_lab's scale 5.0 and a tanh-free Gaussian policy the wheel command is unbounded except by the (−100, 100) clip, so the B2W rim-speed limit (50 rad/s) is enforced by the simulated actuator limits, not by the action config. [inference]
- No B2-W/Go2-W RL paper or config found rewards air time, stance retraction or stepping at speed; the only explicit stepping-while-rolling behaviour at speed (Go2-W long-distance flat policy, 1.0 m/s) was obtained by increasing torque/action-rate penalties and adding slow EMA observations, i.e. for thermal load sharing, not propulsion. [inference]
- The B2-W official 15 km/h (4.17 m/s) is ~74% of the 5.6 m/s rim speed implied by 50 rad/s x 0.1125 m; the footnote that speed is "limit[ed] for security purposes" means the hardware ceiling is the rim speed, not the leg. [inference from spec]

### Gaps
- No paper reports a B2-W RL running speed; the only B2-W numbers are Unitree specs. robot_lab has no documented top speed for its B2W policy.
- The MDPI Machines 14(5):568 paper (contrastive history-aware RL for quadrupedal wheel-legged robots) returned HTTP 403 on all attempts; its rewards/speeds are unknown.
- Hou et al. 2026 (340 kg robot, 3.80 m/s) full text not accessible; the action/reward tables could not be extracted.
- FLORES, ATRos and MUJICA do not give wheel action scales or (ATRos/MUJICA) reward weights.

---

## KQ4. Wheeled bipeds (Diablo, Tron1, Ascento, TITA, Wheel-Legged-Gym) — only where they jump or step at speed

### Takeaway
No source found in this search documents a wheeled biped jumping or stepping while driving at speed with RL; the public repos (Wheel-Legged-Gym, Col_DIABLO_Issac_RL) expose no jump or wheel-specific reward terms on their landing pages, and the one hybrid wheeled jumping-robot paper found is a simulated two-wheeled prismatic hopper.

### Cited Findings
- `clearlab-sustech/Wheel-Legged-Gym` (Isaac Gym, 700 stars): tasks `wheel_legged` (open-chain robot, various terrains), `wheel_legged_vmc` (VMC to deploy on closed-chain robots), `wheel_legged_vmc_flat`; no reward terms, action space, max speed or paper linked on the README; built on legged_gym / rsl_rl — [GitHub](https://github.com/clearlab-sustech/Wheel-Legged-Gym)
- `DDTRobot/Col_DIABLO_Issac_RL`: fork of L-SY/wheeled_bipedal_gym, single `--task=diablo`, "some reward functions were modified and models were replaced", convergence "about three thousand iterations"; no jump/wheel reward terms or speeds listed — [GitHub](https://github.com/DDTRobot/Col_DIABLO_Issac_RL)
- Dinev et al., "Modeling and Control of a Hybrid Wheeled Jumping Robot" (arXiv 2003.01440): two-wheeled robot with a prismatic extension joint, jumps over obstacles and swings up in simulation; whether jumps occur at speed is not stated on the abstract page — [arXiv 2003.01440](https://arxiv.org/abs/2003.01440)
- CTBC (arXiv 2509.02986) covers contact-triggered blind climbing for wheeled bipeds (not jumping at speed) — [arXiv 2509.02986](https://arxiv.org/pdf/2509.02986) (search snippet only)
- robot_lab includes a `config/wheeled/ddtrobot_tita` velocity task (TITA wheeled biped) — [robot_lab tree](https://api.github.com/repos/fan-ziqi/robot_lab/git/trees/main?recursive=1)

### Inferences
- Wheeled-biped work found is about balance, terrain and climbing; nothing indicates leg-propelled speed beyond rolling for bipeds. [inference]

### Gaps
- Repo-level reward files for Wheel-Legged-Gym / Diablo were not opened (README only); Tron1 and Ascento jump-at-speed claims were not found and not searched exhaustively.

---

## KQ5. Has any wheeled quadruped exceeded its wheel no-load speed by bounding/galloping with flight phases? Why / why not?

### Takeaway
No. Every quantitative data point found sits below the rim speed: ANYmal 5.0 vs 6.3 m/s (RL), B2-W 4.17 vs ~5.6 m/s (spec), PAW bounding 0.81-0.99 m/s vs 2.0 m/s rolling (and the PAW thesis reports that actively driving the wheels during bounding LOWERED speed and efficiency). The only wheeled quadruped with a stated speed above typical rim limits, Tencent's Max (25 km/h), rolls on knee-mounted wheels and cannot step and roll simultaneously. No paper offers a torque-speed/flight-time analysis of leg-propelled speed beyond rolling for a wheeled quadruped.

### Cited Findings
- ANYmal-on-wheels RL: peak 5.0 m/s on flat terrain; hardware limit 6.3 m/s from 45 rad/s x 0.14 m; legs "relatively static" while driving; stepping only on steep slopes > 0.5 m/s — [arXiv 2405.01792 HTML](https://arxiv.org/html/2405.01792v1)
- ANYmal-on-wheels MPC/TO: 4 m/s maximum (Keep Rollin'), 2 m/s hybrid trot (Rolling in the Deep), 2.5 m/s max reliable (whole-body MPC); pure driving is the high-speed phase — [ar5iv 1809.03557](https://ar5iv.labs.arxiv.org/html/1809.03557), [arXiv 1909.07193](https://arxiv.org/html/1909.07193v3), [arXiv 2010.06322](https://arxiv.org/html/2010.06322v2)
- Unitree B2-W: 15 km/h max, 50 rad/s max wheel speed, 225 mm wheel diameter, 85 kg — [Unitree B2-W page](https://www.unitree.com/mobile/b2-w/)
- Unitree Go2-W: speed 0-2.5 m/s, 18 kg — [Unitree Go2-W page](https://www.unitree.com/mobile/go2-w/) (search snippet)
- Go2-W wheels-only racing RL: peak 2.23 m/s measured with a 3.0 m/s command bound — [arXiv 2606.26313 HTML](https://arxiv.org/html/2606.26313v1)
- PAW (McGill, Smith/Sharf/Trentini): rolling "maximum cruising speed of 2.0 m/s" and >2500 m range (ICRA 2006); bounding gait with a clear flight phase, speed regulated from 0.81 m/s to 0.99 m/s by leg take-off angle (IROS 2006); IJRR 2010 tested that "the addition of distally mounted actuated wheels can be used in running gaits such as the bound" and found both hypotheses valid — [Semantic Scholar, PAW ICRA 2006](https://www.semanticscholar.org/paper/PAW:-a-hybrid-wheeled-leg-robot-Smith-Sharf/ffd90deac1ef29ffc90e8ca96abdbee6a5cb2106), [ResearchGate, IROS 2006](https://www.researchgate.net/publication/221064621_Bounding_Gait_in_a_Hybrid_Wheeled-Leg_Robot), [SAGE IJRR 2010](https://journals.sagepub.com/doi/10.1177/0278364909336807) (all from search snippets; full texts returned 403)
- PAW thesis (Smith, "Galloping, Bounding and Wheeled-Leg Modes of Locomotion on Underactuated Quadrupedal Robots"): "detailed examination of the gaits reveals lower speeds and efficiency as well as decreased repeatability when the wheels are actively controlled" during bounding; galloping "may offer improved efficiency compared to bounding" — [academia.edu](https://www.academia.edu/10254269/Galloping_Bounding_and_Wheeled_Leg_Modes_of_Locomotion_on_Underactuated_Quadrupedal_Robots) (search snippet; page returned 403)
- Tencent Max: 14 kg, wheels mounted on the knees with a switching mechanism; "can glide at speeds of up to 25km/h" (6.9 m/s); later paper notes Max "shares the limitation of being unable to perform simultaneous hybrid locomotion" — [CnTechPost](https://cntechpost.com/2021/03/02/tencent-unveils-max-its-first-in-house-developed-quadruped-robot/), [EyeShenzhen](https://www.eyeshenzhen.com/content/2021-03/10/content_24033220.htm), [Max T-ASE paper (ResearchGate)](https://www.researchgate.net/publication/376942716_Max_A_Wheeled-Legged_Quadruped_Robot_for_Multimodal_Agile_Locomotion) (search snippets)
- Hou et al. 2026: 340 kg wheeled-legged robot, 3.80 m/s max measured; whether legs step at that speed is not accessible — [Springer](https://link.springer.com/article/10.1007/s10846-026-02423-8)
- General statement in a 2026 wheel-legged humanoid paper: wheel-legged locomotion "achieves the lowest energy consumption under the same velocity conditions" because it "relies on continuous wheel rolling" — [arXiv 2604.21541](https://arxiv.org/pdf/2604.21541) (search snippet)
- No search result (queries: "wheeled quadruped bounding gait flight phase RL", "wheel-legged galloping legs propel faster than wheels", "Go2-W jump flight phase RL") returned a paper, video or benchmark claiming body speed above wheel rim speed for a wheeled quadruped — [search 1](https://arxiv.org/pdf/2601.10723), [search 2](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12292866/) (results were legged-only bounding, R-Taichi rolling-gait, PAW)
- Cross-reference only: Yang et al., arXiv 2601.10723, "Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware Nominal Gait Selection" (covered by another researcher) — [arXiv 2601.10723](https://arxiv.org/pdf/2601.10723)

### Inferences (physics reasoning, not from a source)
- In pure rolling, body speed v = ω·r with all wheels loaded; the ceiling is the wheel no-load speed at the torque needed to overcome rolling resistance and drag, i.e. below the nominal no-load point on the torque-speed line. [inference]
- During a hybrid stance phase the contact point can be moved backwards relative to the body by leg retraction (hip/knee), so v = ω·r + v_retract is kinematically possible for that leg; but the wheel then must spin at the ground speed, so a wheel already at no-load speed would be back-driven above it, acting as a brake (EMF exceeds bus voltage) unless the drive allows free-wheeling. Nothing in the surveyed papers models or exploits this; every surveyed config penalises wheel acceleration and (robot_lab) wheel spin in the air. [inference]
- A flight phase (bound/gallop) decouples v from ω·r only while airborne; at touchdown each wheel must match ground speed or slip (penalised in most configs). Flight time is limited by leg thrust and landing impact; for 85 kg B2-W the energy and impact cost of flight at 4-5 m/s is large, which is consistent with Unitree not advertising any running mode for B2-W. [inference]
- The PAW evidence points the other way: adding active wheels to bounding reduced speed, and bounding was half the rolling speed. The absence of any counter-example in 2021-2026 RL work is therefore documented, not merely assumed. [inference]

### Gaps
- No paper analysing the torque-speed curve / stance-retraction / flight-time limits of wheeled-quadruped leg propulsion was found; the only analysis above is my own.
- The exact PAW wheel radius and mass, and the quantitative "active wheels during bounding" speed comparison from the IJRR 2010 paper, were not accessible (403).
- No video evidence with measured speeds for B2-W/Go2-W running (as opposed to rolling) was found.

---

## KQ6. Wheel-specific reward terms across works (slip, air time, wheel velocity, stance retraction, stepping encouragement/discouragement)

### Takeaway
Wheel-specific shaping in the literature is limited to: (a) wheel joint velocity/acceleration L2 penalties (Learning-to-Recover −2e-2; robot_lab wheel-acc −2.5e-10/−2.5e-9; UniLab −2.5e-9), (b) a slip penalty (Go2-W long-distance −0.1 rough, removed for the hybrid flat policy; robot_lab `feet_slide` available but weight 0), (c) robot_lab's `wheel_vel_penalty` (wheel spin while airborne, weight 0), and (d) excluding wheels from action-rate / joint-position terms. No work uses a wheel air-time reward or a stance-retraction term; stepping is encouraged only indirectly (terrain, thermal penalties, EMA observations) or by a stance-posture reward that discourages it.

### Cited Findings
- Lee 2024: joint velocity/acceleration and smoothness penalties restricted to the 12 leg joints (Σ_{i=1..12}), i.e. wheels are exempt; body-contact penalty on non-wheel contacts; no slip/air-time terms — [arXiv 2405.01792 HTML](https://arxiv.org/html/2405.01792v1)
- Learning to Recover: wheel velocity Σq̇_k² scale −2e-2 kept outside the curriculum weight; action-rate term excludes wheel actions; support-state reward when all four wheels touch the ground (no weight given) — [arXiv 2506.05516 HTML](https://arxiv.org/html/2506.05516v2)
- Go2-W long-distance: slip −0.1 (rough) / 0 (flat); torque_limits −0.01 / 0; leg_effort_std −0.01 / −0.03; action_curvature −0.1 / −0.5; foot lifting "encouraged only indirectly, through terrain and reward changes" — [arXiv 2606.21387 HTML](https://arxiv.org/html/2606.21387)
- robot_lab B2W/Go2W: `wheel_vel_penalty` (in-air wheel spin) weight 0; `joint_acc_wheel_l2` −2.5e-10 (B2W) / −2.5e-9 (Go2W); `joint_vel_wheel_l2`, `joint_torques_wheel_l2`, `joint_vel_limits` (wheels) all 0; `feet_air_time` 0; `feet_slide` 0; `feet_contact_without_cmd` +0.1 (rewards keeping wheels down when standing); `stand_still` −2.0 and `joint_pos_penalty` −1.0 push the legs toward the default pose (discouraging stepping) — [robot_lab B2W cfg](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/unitree_b2w/rough_env_cfg.py), [robot_lab rewards.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/mdp/rewards.py)
- Go2-W racing: foot contact force magnitude −1.5e-4, non-foot contact −12.0, diagonal leg symmetry −0.05, loss of wheel-ground contact penalised (no weight) — [arXiv 2606.26313 HTML](https://arxiv.org/html/2606.26313v1)
- FLORES: static pose 5.0 and dynamic pose 1.0 rewards, no wheel terms — [arXiv 2507.22345 HTML](https://arxiv.org/html/2507.22345v2)
- UniLab Go2W: wheel-joint acceleration L2 −2.5e-9, hip position −2.0, joint position penalty −1.0, no slip/air-time — [arXiv 2605.30313 HTML](https://arxiv.org/html/2605.30313)
- Chamorro 2024: mentions "feet air time" shaping for the generic multi-robot setup without weights; stepping on ANYmal-wheels emerges only with a terrain boolean in the observation — [arXiv 2402.06143 HTML](https://arxiv.org/html/2402.06143v1)
- MPC analogue of "stepping encouragement": the kinematic leg utility threshold ū and neighbouring-leg check (Bjelonic 2021) — [arXiv 2010.06322 HTML](https://arxiv.org/html/2010.06322v2)

### Inferences
- A controller intended to exceed rim speed would need the opposite of the standard shaping: no wheel-acceleration penalty, no in-air wheel-spin penalty, an air-time or flight-phase reward, and a wheel actuator model with a torque-speed curve so the policy can discover that stance retraction adds speed; none of the surveyed configs provides this. [inference]

### Gaps
- Weights for ATRos' "wheel-related reward functions" and MUJICA's reward table are not published in the papers.
- Exact `wheel_vel_penalty` source text could not be quoted verbatim (summariser limit); the logic above is paraphrased from the file.
