# Energy-efficient / CoT-minimising RL locomotion for wheeled-legged and legged quadrupeds, energy-driven gait selection, and high-speed wheeled-legged locomotion (2025+)

Context used for applicability judgements: DHAV-Hy, 22.9 kg, 16 DoF (12 position-controlled legs, 4 velocity-controlled wheels, r = 0.086 m, 40 rad/s, so the rolling limit is 3.44 m/s), BLDC torque droops linearly with speed, blind, 50 Hz, fixed proprioceptive observation layout, a single TorchScript network, PPO in MuJoCo (mjlab/rsl_rl). Current energy term: r = -0.05 * sum_16 max(0, tau*qdot) / (m g max(|v_cmd|, 0.5)). Combined with a full wheel-slip penalty, it cut top speed from 3.55 to 3.08 m/s.

Verification status: every arXiv id below was opened on arxiv.org (abs or html) during this research, except where marked UNVERIFIED. Where an html page was truncated or a figure value was not in the extracted text, I say so.

## Q1. Which 2025+ papers explicitly minimise CoT or energy in RL locomotion (wheeled-legged or legged), with what exact reward formula and weight? Is wheel power included?

### Takeaway
Almost every 2025+ paper uses mechanical joint power, either |tau*qdot| (absolute) or [tau*qdot]+ (positive only), summed over joints. None of the RL locomotion papers found models electrical or motor-loss power. Only two wheeled-legged papers give numbers. Yang et al. (IROS 2025) uses a tiny weight of -1e-5 on ||tau·qdot||^2, but evaluates with sum_16 |tau||qdot| including the wheels. Lee et al. (Science Robotics, background) reports CoT_mech = sum[tau*qdot]+/(m g |v|) over all joints. The most transferable idea is AER's speed-normalised, bounded exp() energy reward (sigma_x = 1000, sigma_z = 500), together with LoComposition's linear ramp of the energy weight over 12k iterations.

### Cited Findings

**P1. Yang, Yang, He, Yang, Sui, Mo, "Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware Nominal Gait Selection". IROS 2025 (Hangzhou, pp. 18919-18925); arXiv 2601.10723 (submitted 23 Dec 2025).** [arXiv abs](https://arxiv.org/abs/2601.10723), [html](https://arxiv.org/html/2601.10723)
- Method: a hierarchical framework. A power-prediction network forecasts the energy of each candidate gait over a 1 s horizon, the lowest-energy nominal gait is selected, and a residual RL policy corrects that gait. — [arXiv abs](https://arxiv.org/abs/2601.10723)
- Energy reward (Table II): ||tau·qdot||^2 with weight -1e-5. Joint torques ||tau||^2 also get -1e-5. For scale, forward and lateral tracking are each 2·exp(-4·err^2), yaw tracking 3, residual-action penalty -0.3, orientation -2, collision -2. — [html](https://arxiv.org/html/2601.10723)
- Power model: mechanical only (torque x velocity). The evaluation metric p_cost = sum_{i=1..16} |tau_i|·|qdot_i| explicitly includes the 4 wheel motors. On hardware, torque is estimated from motor current. Electrical and motor-loss terms are not modelled. — [html](https://arxiv.org/html/2601.10723)
- Wheel trick: when a wheel is not in ground contact, its velocity command is held at the previous step's value "to conserve energy". — [html](https://arxiv.org/html/2601.10723)
- Robot: modified Unitree Go1, 16 kg in total, rubber wheels driven by T-motor AK80-6. The wheel radius is given only symbolically. — [html](https://arxiv.org/html/2601.10723)
- Results: "up to 35%" energy reduction versus fixed-gait baselines, with "comparable" velocity tracking. Evaluation used vx in [-1, 1] m/s, vy in [-0.7, 0.7] m/s and yaw rate in [-0.7, 0.7] rad/s in MuJoCo sim-to-sim, with 1000 robots for 1 min each. No CoT values and no top speed appear in the extracted text, and the abstract ("comparable") and body ("consistently outperforms") are not fully consistent on tracking. — [abs](https://arxiv.org/abs/2601.10723), [html](https://arxiv.org/html/2601.10723)

**P2. Liang, Sun, Zhu, Zhang, Xiong, Wang, Li, Sreenath, Tomizuka, "Adaptive Energy Regularization for Autonomous Gait Transition and Energy-Efficient Quadruped Locomotion" (AER). ICRA 2025; arXiv 2403.20001 (v1 Mar 2024, v2 Mar 2025).** [abs](https://arxiv.org/abs/2403.20001), [html](https://arxiv.org/html/2403.20001)
- Energy reward (Eq. 4): R_en = exp( - sum_i |tau_i|·|qdot_i| / (sigma_en,x·|v_x| + sigma_en,z·|omega_z|) ), with sigma_en,x = 1000 and sigma_en,z = 500. The total reward is R = (R_motion + alpha_en·R_en)·exp(-R_aux), with alpha_en = 1.0, which the paper says is "not that sensitive". — [html](https://arxiv.org/html/2403.20001)
- Power uses absolute values (not clipped to positive), on the grounds that "a motor does not get charged back even when the applied torque is opposite to the motion". — [html](https://arxiv.org/html/2403.20001)
- The velocity dependence comes from normalising by commanded distance per unit time, not from a velocity-dependent weight. The reward is bounded in (0, 1]. — [html](https://arxiv.org/html/2403.20001)
- Robot: Unitree Go1 (legged, no wheels), IsaacGym. Training commands go up to ±5 m/s in simulation. Hardware was commanded up to 2.5 m/s. — [html](https://arxiv.org/html/2403.20001)

**P3. Kordos, Franz, Rappenecker, Hausdörfer, Schoellig, Kolev, Martius, "LoComposition: Terrain-Adaptive Energy-Efficient Quadruped Locomotion without Gait Priors". arXiv 2606.15896 (v2, 2026), preprint with no venue listed.** [html](https://arxiv.org/html/2606.15896)
- Energy penalty: l_Power = lambda_E(k)·sum_j |tau_j qdot_j|, with a linear curriculum lambda_E(k) = lambda_E^max·min(k/K_E, 1), K_E = 12,000 PPO iterations and lambda_E^max = 0.008. Reward r = r_track - l_Power. Operational limits (torque, joint velocity and acceleration, action rate, orientation) are handled by Constraints-as-Terminations (CaT) with p_max = 0.25, not by rewards. — [html](https://arxiv.org/html/2606.15896)
- Simulated CoT averaged over 0.6-1.6 m/s on flat ground: LEP (theirs) 0.28, LP (no energy) 1.18, PEP (limits as penalties instead of CaT) 0.34, RP (reward baseline) 0.64. Hardware (Go2, 1 m/s): LEP 0.73 vs LP 1.49. — [html](https://arxiv.org/html/2606.15896)
- Adding the energy term reduced CoT by 76% (1.18 to 0.28), cost some terrain level (3.72 to 3.11), and shifted the gait from bounding to trotting. — [html](https://arxiv.org/html/2606.15896)

**P4. Issa, Singh, Tsaritsin, Kolyubin (ITMO), "Energy-Efficient Gait Adaptation via Hierarchical Reinforcement Learning for Quadrupedal Locomotion Across Diverse Terrains". arXiv 2610.10297 (7 Oct 2026), preprint.** [html](https://arxiv.org/html/2610.10297)
- CoT = sum_i |tau_i qdot_i| / (m g |v_x|). The high-level reward is r_HL = exp(-sum_t sum_i |P_t^i| / (sigma_x|v̄_x| + sigma_z|ω̄_z|)) - 0.1||g_k - g_{k-1}||^2 + 0.002·sum r_LL, which is AER-style. The sigma values are not given. — [html](https://arxiv.org/html/2610.10297)
- A high-level policy outputs an 11-D gait-parameter vector every 25 low-level steps (0.5 s). — [html](https://arxiv.org/html/2610.10297)
- CoT on Go1 in simulation (HRL / AER alpha=1 / WTW trot / Fast&Efficient):
  - 1.0-1.5 m/s: 0.384 / 0.681 / 0.680 / 1.240
  - 2.0-2.5 m/s: 0.495 / 0.831 / 0.719 / 0.966
  - The paper claims average reductions of 27.7% vs AER, 33.5% vs WTW and 70.5% vs F&E. AER is better in the 0-0.5 m/s bin (0.572 vs 0.762).
  — [html](https://arxiv.org/html/2610.10297)

**P5. Sun, Ji, Qu, Wang, Zhang, "ATRos: Learning Energy-Efficient Agile Locomotion for Wheeled-legged Robots". arXiv 2510.09980 (Oct 2025), 4-page paper submitted to the IROS 2025 wheeled-legged workshop.** [abs](https://arxiv.org/abs/2510.09980), [html](https://arxiv.org/html/2510.09980)
- Robot: Unitree Go2-W, 16 DoF (12 legs + 4 wheels), 50 Hz. Leg action is q_des = k_l·a_leg + q_ref. The wheel action k_w·a_wheel is a velocity target. — [html](https://arxiv.org/html/2510.09980)
- The paper claims "an energy-aware reward design that explicitly penalizes excessive power consumption", but gives no formula, no weight, no statement on wheel power, no CoT and no speeds. — [html](https://arxiv.org/html/2510.09980)

**P6. Huang et al., "ECO: Energy-Constrained Optimization with Reinforcement Learning for Humanoid Walking". IEEE T-ASE vol. 23, pp. 4861-4876, 2026; arXiv 2602.06445.** Humanoid, not quadruped; included for the constrained formulation. [abs](https://arxiv.org/abs/2602.06445), [html](https://arxiv.org/html/2602.06445), [IEEE](https://ieeexplore.ieee.org/document/11396018/)
- Energy as a constraint: C1 = sum_j |tau_j qdot_j| per step, with discounted constraint E[sum_t gamma^t C1] ≤ b1 (energy discount 0.90). b1 = 60 / 70 / 80 J for target speeds of 0.1 / 0.15 / 0.2 m/s. — [html](https://arxiv.org/html/2602.06445)

**Background (pre-2025, labelled). Lee, Bjelonic, Reske, Wellhausen, Miki, Hutter, "Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots". Science Robotics 2024; arXiv 2405.01792.**
- Evaluation metric: COT_mech = sum_all joints [tau·thetadot]+ / (m g |v_xy|), which is positive-only and appears to include the wheels ("all joints"). The low-level reward penalises torque (tau^2), but its weights are in the supplement, which was not read. — [html](https://arxiv.org/html/2405.01792)

### Inferences
- Our formula, sum_16 max(0, tau·qdot)/(m g max(|v_cmd|, 0.5)), is already close to the published CoT_mech of Lee et al. It is positive-only, includes the wheels, and is speed-normalised, so it is a faithful proxy for a P/(m g v) score metric. The structural difference from AER is that ours is a linear, unbounded penalty, while AER's exp(-P/(sigma·|v_cmd|)) is a bounded bonus that saturates at 1 and contributes almost nothing once power is large. That bounded form is a plausible reason AER reports low sensitivity to alpha_en.
- Converting AER to our units: sigma_x = 1000 W/(m/s) on a ~12 kg Go1 corresponds to normalising by roughly 8.5·m·g. With our 22.9 kg, an equivalent scale would be about sigma_x ≈ 1900 (my scaling, not from a paper).
- None of the 2025+ RL papers model wheel or BLDC electrical losses such as I^2 R or speed-dependent torque droop. If the score uses measured P, mechanical power under-counts copper loss at high torque. A torque-squared proxy (Yang's ||tau||^2 at -1e-5) is the cheapest stand-in for copper loss.
- Yang et al.'s actual RL energy weight (-1e-5 on a squared term) is tiny. Its efficiency gains come mainly from gait selection (wheels-only "driving" whenever possible), not from the reward.

### Gaps
- Numeric CoT for Yang et al. 2601.10723 is only in Fig. 5, which is not in the extracted text. The wheel radius and top speed are not stated.
- ATRos gives no energy formula or weight.
- No 2025+ RL locomotion paper was found that uses an electrical or motor-loss power model (I^2 R, efficiency maps) in the reward, for legged or wheeled robots. This may exist but was not found.
- Lee et al. reward weights are in the Science Robotics supplementary material, which was not read.

## Q2. Which papers show gait transitions emerging from energy minimisation (walk-trot-gallop, roll vs step), and what speeds and CoT do they report?

### Takeaway
For legged robots, AER (ICRA 2025) gives the clearest result: four-beat walk below 0.4 m/s, two-beat walk at 0.4-1.1, trot at 1.1-1.7 and fly-trot above 1.7 m/s on Go1, all from a single bounded energy reward. For wheeled-legged robots, the evidence is that energy and CoT minimisation makes the policy drive whenever terrain allows and step only when needed. Yang et al. do this by explicit gait selection over a {drive, trot, walk} library. Lee et al. (background) see it emerge on its own, with CoT_mech 0.16 at 1.68 m/s, 53% lower than legged ANYmal. No paper reports energy-driven roll-to-step transitions at high speed (above 3 m/s).

### Cited Findings
- AER on Go1 hardware (alpha_en = 1.0, accelerating at 0.5 m/s^2): four-beat walk at 0-0.4 m/s, two-beat walk at 0.4-1.1 m/s, trot at 1.1-1.7 m/s, fly-trot at ≥1.7 m/s. CoT values are only plotted (Fig. 3, J/m). — [AER html](https://arxiv.org/html/2403.20001)
- Yang et al. gait library (Table I):
  - driving: phases [0,0,0,0], duty factor 0, frequency 0
  - trotting: phases [0,0.5,0,0.5], duty factor 0.4, 1.2 Hz
  - walking: phases [0,0.25,0.5,0.75], duty factor 0.225, 0.8 Hz
  The power network outputs a 3-vector of predicted power per gait over 1 s. Gaits are sampled with probability proportional to exp(-p/tau), and tau is annealed from exploration to exploitation. — [html](https://arxiv.org/html/2601.10723)
- LoComposition: the energy term alone (no gait priors) changes the emergent gait from bounding to trotting, with CoT going from 1.18 to 0.28 in simulation. Adding gait-prior constraints on top of energy (LCEP) is worse (CoT 0.43) than energy alone (0.28). — [html](https://arxiv.org/html/2606.15896)
- ITMO HRL (2610.10297): the high-level, energy-rewarded policy yields pacing at low speed, four-beat walking at moderate speed and trotting at higher speed. Numeric transition speeds are not given. CoT is 0.38-0.50 at 1-2.5 m/s on Go1 in simulation. — [html](https://arxiv.org/html/2610.10297)
- ATRos (Go2-W): without predefined gaits, the policy "tends to utilize its wheels for rolling" on grass and uses combined wheel-leg motion for stair ascent. This is qualitative only. — [html](https://arxiv.org/html/2510.09980)
- Background, Lee et al. 2024:
  - The robot mostly drives on flat ground because the objectives minimise CoT and tau^2, and steps on uneven ground.
  - In simulation, stepping emerged on steep slopes at command speeds above 0.5 m/s.
  - CoT_mech was 0.16 at an average of 1.68 m/s. The paper describes this as "three times the speed with a 53% lower COT" than ANYmal.
  - During driving, leg joints contribute only about 0.01 CoT.
  — [html](https://arxiv.org/html/2405.01792)
- Background: Fu et al. 2021 (energy-gait emergence) is cited by AER as needing a separate run per speed because of an unbounded, speed-dependent energy weight. — [AER html](https://arxiv.org/html/2403.20001)

### Inferences
- For a wheeled quadruped on flat ground, the energy-optimal gait at moderate speed is pure rolling, with leg power near zero (Lee: about 0.01 CoT from legs). An energy term therefore pushes the policy to keep the legs still and roll. Near or above the 3.44 m/s rolling limit, the only extra thrust available is leg stepping or pushing. Leg stepping costs far more power, so the energy term directly opposes the behaviour that delivers top speed. This fits our 3.55 to 3.08 m/s drop: 3.55 m/s is above the 3.44 m/s rolling limit, so legs or wheel slip must have contributed, and penalising both energy and slip removes both mechanisms.
- Yang-style explicit gait selection needs a gait phase or nominal-gait signal, which our fixed observation layout cannot carry. The transferable part is the idea of a learned power predictor, for example as an auxiliary output of our estimator, used only in the reward or curriculum. That would not change policy inputs.

### Gaps
- No 2025+ wheeled-legged paper found reports an energy-driven transition from pure rolling to roll-plus-stepping at high speed, or CoT values above 3 m/s.
- AER's CoT numbers are figure-only.

## Q3. How do high-speed wheeled-legged policies (e.g. >3 m/s) combine wheels and legs for propulsion beyond the wheel speed limit, and what rewards or curricula get there?

### Takeaway
I found no 2025+ paper that explicitly exceeds the wheel rolling-speed limit by leg propulsion on a wheeled quadruped. The best-documented learned wheeled-legged top speed is Lee et al. 2024 (background): 5.0 m/s, below its 6.3 m/s rolling limit (79%). Our 3.55 m/s already exceeds our 3.44 m/s rolling limit. The most transferable 2026 results come from legged sprinting: BP2 reaches 13.2 m/s on a treadmill (RA-L 2026) using a refined actuator torque-speed model plus adaptive command scheduling and a two-stage curriculum.

### Cited Findings
- Lee et al. (Science Robotics 2024, background): peak 5.0 m/s on flat terrain, with a hardware limit of 6.3 m/s (45 rad/s x 0.14 m wheel radius). The Discussion says "up to 6.2 m/s", which is inconsistent. Commands were sampled at vx in [-2.5, 2.5] m/s, and no explicit speed curriculum is described in the main text. — [html](https://arxiv.org/html/2405.01792)
- Tao, Cheng, Lan, Yuan, Jin, Wang, "Extending the Speed Limit of Quadrupedal Locomotion via Refined Actuator Modeling and Adaptive Command Scheduling". RA-L 2026 (early access); arXiv 2609.13289.
  - BlackPanther2, 36.5 kg, legged.
  - The refined actuator model captures high-speed voltage coupling and magnetic saturation, giving an accurate torque-speed envelope, which prevents "non-physical policy exploitation".
  - Training uses a two-stage curriculum plus adaptive command scheduling (ACS).
  - Top speed is 13.2 m/s on a treadmill and 11.65 m/s outdoors. No energy or CoT is reported.
  — [abs](https://arxiv.org/abs/2609.13289)
- Tao, Jin, Cheng et al., "Breaking speed scaling in quadrupedal robots via Huygens' coupled-pendulum dynamics". arXiv 2609.13290 (Sep 2026), preprint. Inter-limb inertial coupling reduces the peak joint torque needed for fast periodic motion. Reports 10.74 m/s (Froude 21.4) and a 100 m sprint in 12.2 s. No CoT is reported. — [abs](https://arxiv.org/abs/2609.13290)
- "Learning-Based Hybrid Locomotion Control for a Heavy Wheeled-Legged Robot in Challenging Terrains". J. Intelligent & Robotic Systems 2026: an RL controller on a heavy (>340 kg per search snippet) wheeled-legged robot, with a maximum measured outdoor speed of 3.80 m/s. — [Springer](https://link.springer.com/article/10.1007/s10846-026-02423-8). PARTIALLY UNVERIFIED: the paywall redirect blocked the full text, so authors, rewards and wheel limit are unknown.
- Go2-W racing with active roll MPC (arXiv 2606.26313): MPC, not RL. Active roll via uneven leg extension cut the mean load-transfer ratio by up to 44%, made the fastest lap 8.7% quicker and raised peak lateral acceleration by 21.3% to 1.98 m/s^2. Go2-W turns by skid steering. — per [search result](https://arxiv.org/html/2606.26313v1); not independently fetched.
- Passive-wheel skating survey (Frontiers Robotics & AI 2026): leg-propelled skating on caster wheels reaches up to 2.1 m/s, and RL is called "especially well suited" to limb-wheel interaction. — [Frontiers](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2026.1857985/full) (search snippet only)

### Inferences
- Our BLDC droop is a torque-speed envelope. BP2's result suggests that modelling the envelope accurately in simulation is the precondition for honest top speed, because an optimistic model lets the policy exploit unphysical thrust. Under our contract this is a simulator-side change with no new inputs. ACS (adaptive command scheduling, i.e. sampling commands near the current achievable frontier) is also contract-compatible.
- Beyond 3.44 m/s, thrust has to come from leg pushing/skating (stance-leg retraction while wheels are at their limit) or from controlled wheel slip. A full slip penalty removes the second option, and the energy term discourages the first. If speed is the primary score, consider making slip a constraint (CaT, or a slip budget) rather than a dense penalty, and gating the energy term off for commands above about 3.2 m/s. These are suggestions; no paper tested them on a wheeled quadruped.

### Gaps
- No 2025+ paper found demonstrates a learned wheeled-legged gait that exceeds the wheel rolling limit, or describes rewards for it. AWARE (arXiv 2604.23761, M20, rolling/stepping/hybrid evasive manoeuvres) and the Go2-W long-distance navigation paper (arXiv 2606.21387) appeared in searches, but their speeds and rewards were not extracted.
- Heavy wheeled-legged 3.80 m/s paper: details are behind a paywall.

## Q4. Constrained-RL or alternative formulations (CaT, Lagrangian PPO, energy budgets, adaptive gains) in 2025+ locomotion, and evidence they beat plain penalty weights

### Takeaway
There is solid evidence that constraints beat penalties for operational limits: LoComposition with CaT has 15x fewer joint-torque-limit violations and lower CoT (0.28 vs 0.34) than the penalty version. For energy itself, ECO (T-ASE 2026, humanoid) shows a PPO-Lagrangian energy budget using 2.3x less real-robot power than a tuned PPO energy penalty at the same speed. ECO reports that low penalty coefficients failed to reduce energy and high ones caused falls. No quadruped or wheeled paper was found that puts energy in a Lagrangian budget.

### Cited Findings
- ECO (arXiv 2602.06445, T-ASE 2026):
  - Uses PPO-Lagrangian: theta update with -sum_i lambda_i·grad J^{Ci}, lambda initialised at 0, multiplier learning rate beta = 1e-3 via Adam, energy budget b1 = 60-80 J (discounted, gamma_c = 0.90). — [html](https://arxiv.org/html/2602.06445)
  - Compared PPO-Lag, CRPO, IPO and P3O. P3O gave similar energy, but PPO-Lag converged faster and more stably. — [search result summary of arXiv 2602.06445](https://arxiv.org/abs/2602.06445)
  - Real robot: ECO 1.749 W at 0.122 m/s, PPO-penalty 3.908 W at 0.126 m/s, MPC 9.118 W at 0.124 m/s. — [html](https://arxiv.org/html/2602.06445)
  - On the penalty baseline: "Lower coefficients failed to reduce energy consumption, while higher ones caused instability and frequent falls." — [html](https://arxiv.org/html/2602.06445)
  - Note: the multiplier update as printed has an apparent sign typo (it decreases lambda when cost exceeds the budget). — [html](https://arxiv.org/html/2602.06445)
- LoComposition (2606.15896): CaT for operational limits (stochastic termination probability delta_t, reward scaled by (1 - delta_t), p_max = 0.25).
  - The penalty variant PEP violates the torque limit about 15x more often than LEP (1.9% vs 0.50% overall violation) and has higher CoT (0.34 vs 0.28).
  - The pure reward baseline RP had 13.3% violations and CoT 0.64.
  - Energy stays a penalty, ramped over 12k iterations, and was never tested as a constraint.
  — [html](https://arxiv.org/html/2606.15896)
- Srisuchinnawong & Manoonpong, "Gain Tuning Is Not What You Need: Reward Gain Adaptation for Constrained Locomotion Learning" (ROGER). RSS 2025; arXiv 2510.10759.
  - Adapts the gain ratio between primary reward and penalty online. The ratio drops as learning nears constraint thresholds and rises in safe states.
  - Claims up to 50% more primary reward than equivalent techniques, near-zero violations on a 60 kg quadruped, and in MuJoCo 60% less torque usage with comparable or higher reward.
  - The baselines are not named in the abstract.
  — [abs](https://arxiv.org/abs/2510.10759)
- Background: CaT, Chane-Sane et al., "Constraints as Terminations for Legged Locomotion Reinforcement Learning", arXiv 2403.18765 (2024; I recall IROS 2024, not re-verified). — [arXiv](https://arxiv.org/pdf/2403.18765)
- Also seen but not read (UNVERIFIED content):
  - "Constraints as Rewards" (arXiv 2501.04228, 2025).
  - "Adversarial Constrained Policy Optimization" (arXiv 2410.20786): adaptive cost budgets, with a multi-constraint quadruped velocity-tracking task and a Lagrange-multiplier learning rate of 0.035 per the snippet.
  — [search results](https://arxiv.org/pdf/2410.20786)

### Inferences
- An energy budget enforced by a Lagrangian, e.g. E[CoT-proxy] ≤ b(v_cmd), lets the speed and tracking reward stay dominant. The multiplier only grows when the budget is exceeded, so it cannot "kill" speed the way a fixed w = 0.05 can. This is a runner-side change in rsl_rl PPO (an extra cost critic and a lambda update) and does not change policy inputs or outputs, so it fits the contract.
- CaT is the lowest-effort change in mjlab/rsl_rl, because it only scales rewards/dones. Moving wheel slip (and possibly the torque/velocity limits) from penalty to CaT constraint, and keeping a small or ramped energy penalty, mirrors the configuration with the best LoComposition result.

### Gaps
- No 2025+ paper found compares an energy Lagrangian with an energy penalty on a quadruped or wheeled-legged robot, or at high speed. ECO is humanoid at 0.1-0.2 m/s.
- Full CaT/Lagrangian comparisons in ROGER were not read.

## Q5. Reported pitfalls: energy penalties producing slow or frozen policies, and interaction with speed curricula

### Takeaway
Too much energy weight causes the robot to stop tracking high speeds. In AER, alpha_en = 1.5 made output velocity "drop to zero" above 1.9 m/s commands. Too little weight gives bouncing, inefficient gaits. ECO reports that penalties either fail to reduce energy or cause falls. The published mitigations are:
- normalise by commanded speed and bound the reward (AER exp form)
- ramp the energy weight in only after tracking is learned (LoComposition: linear over 12k iterations)
- move limits into constraints (CaT) or energy into a Lagrangian budget (ECO)
- adapt gains online (ROGER)

### Cited Findings
- AER: alpha_en = 1.5 leads to "the output velocity drops to zero in this range" for reference speeds above 1.9 m/s. alpha_en = 0 or 0.5 gives a bouncing gait with much higher CoT. On rough terrain the velocity range had to be limited to ±1.5 m/s. — [html](https://arxiv.org/html/2403.20001)
- AER on Fu et al. (background): unbounded reward terms and a speed-dependent energy weight caused instability, forcing separate runs per speed. — [html](https://arxiv.org/html/2403.20001)
- ITMO HRL: end-to-end AER with alpha = 0.5 on AlienGo produced a crouched, unstable posture, which shows sensitivity to robot mass. Removing the energy reward made CoT explode (1.249 to 17.118 at the lowest speed). — [html](https://arxiv.org/html/2610.10297)
- ECO: penalty coefficients are either ineffective (low) or destabilising (high, with falls). — [html](https://arxiv.org/html/2602.06445)
- Energy-Efficient Motion Planner for Legged Robots (arXiv 2503.06050, IROS 2025, Unitree A1): notes it is hard to give energy terms significant weight without local optima where the robot fails to follow velocity commands or avoids movement entirely. — [arXiv](https://arxiv.org/abs/2503.06050). Taken from the search snippet; the full text was not fetched.
- LoComposition: energy is ramped linearly from 0 to 0.008 over 12k iterations. The energy term reduced the achievable terrain level from 3.72 to 3.11, a measurable capability cost even when ramped. — [html](https://arxiv.org/html/2606.15896)
- BP2 high-speed work: an accurate actuator model prevents "non-physical policy exploitation", and adaptive command scheduling stabilises learning over a wide command distribution. — [abs](https://arxiv.org/abs/2609.13289)

### Inferences (applied to DHAV-Hy)
- Our max(|v_cmd|, 0.5) floor matches AER's speed normalisation, but it is linear and unbounded. A bounded form, w·exp(-P/(sigma·m g·max(|v_cmd|, v0))), caps the gradient at high power, which is exactly the regime of top-speed sprinting.
- The energy term should be ramped in after the speed curriculum has reached its maximum, following LoComposition's schedule. Applying it from the start, alongside the speed curriculum, risks the AER-style collapse at high commands.
- For commands near or above the 3.44 m/s rolling limit, consider gating the weight (energy weight → 0 above about 3.2 m/s), or using a CoT budget that rises with v_cmd. These are my suggestions, not tested in any paper found.
- Because 3.55 m/s is already above the rolling limit, part of that speed came from slip or leg thrust. A full slip penalty plus energy removes both, which is consistent with the observed 3.08 m/s (about 90% of the rolling limit).
- Torque^2 at a small weight (Yang: -1e-5) is a cheap proxy for BLDC copper loss under speed droop, but no paper validates it against measured electrical power.

### Gaps
- I found no paper that quantifies the speed cost of an energy term at speeds above 3 m/s, or on a wheeled robot with wheel-speed saturation.
- I found no paper that reports how energy penalties interact with a speed-command curriculum. LoComposition ramps energy over iterations, not as a function of the command curriculum level.
