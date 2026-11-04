# Gait learning, gait selection and gait transitions for RL quadrupeds (wheeled-legged focus, clock-free emphasis), 2025+

Contract used to judge applicability (from assignment): DHAV-Hy, 16 DoF (12 position legs + 4 velocity wheels), blind, 50 Hz, policy input is ONLY joint states + IMU + velocity-command history (6 frames, 360 dims, fixed), 16 outputs, one stateless TorchScript MLP-style actor, PPO in MuJoCo (mjlab / rsl_rl). Goals: top speed (rolling limit about 3.44 m/s), low CoT, yaw at speed, 10 kg payload, 10 cm steps, sideways motion.

Verification legend: [V] = arXiv id and venue checked on the arXiv abs page or publisher page during this research. [V-arXiv] = arXiv id checked, no peer-reviewed venue listed. [U] = some detail could not be verified (stated inline).

---

## Q1. Which 2025+ papers learn multiple gaits / gait transitions in one RL policy (wheeled-legged or legged), and how is the gait represented?

### Takeaway
Two families coexist. (a) Explicit-gait methods (clock or phase input, CPG, gait library, contact references, skill indicator) give clean, selectable gaits but need extra inputs at deployment: Yang et al. 2601.10723, AllGaits, Humphreys NMI 2025, Ding et al. 2510.10455, MUJICA. (b) Implicit or emergent methods (no clock in the observation) get gait switching from rewards, terrain and history: Lee et al. Sci. Robot. 2024 (background), ATRos, FLORES, Matsuzawa Go2-W, Liang ICRA 2025, Patrizi 2026. On wheeled-legged robots, the strongest published hybrid roll-or-step behaviour (ETH, Patrizi/IIT, ATRos, FLORES) is clock-free.

### Cited Findings

**ANCHOR: Yang et al., "Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware Nominal Gait Selection" [V]**
- Authors: Xu Yang, Wei Yang, Kaibo He, Bo Yang, Yanan Sui, Yilin Mo. arXiv 2601.10723 (v1 dated 23 Dec 2025 on the abs page). Published at IEEE/RSJ IROS 2025 (Hangzhou), pp. 18919–18925, DOI 10.1109/IROS60139.2025.11246912. — [arXiv abs](https://arxiv.org/abs/2601.10723); [IEEE Xplore](https://ieeexplore.ieee.org/document/11246912/)
- Robot: Unitree Go1 (16 kg) with each foot replaced by a rubber-tyred wheel on a Tmotor AK80-6, giving 16 DoF (12 leg + 4 wheel). Jetson Xavier NX, policy at 50 Hz. — [arXiv HTML](https://arxiv.org/html/2601.10723v1)
- Hierarchy: power-prediction network → gait selection → nominal gait generator (clock-based) → residual RL policy. — [arXiv HTML](https://arxiv.org/html/2601.10723v1)
- Gait library (Table I): Driving, phase offsets [0,0,0,0], swing duty 0, f = 0. Trotting, offsets [0,0.5,0,0.5], DF_swing 0.4, f = 1.2 Hz. Walking, offsets [0,0.25,0.5,0.75], DF_swing 0.225, f = 0.8 Hz. Phase update φ ← (φ + f·dt) mod 1. Swing progress ψ = φ/DF_swing, with the swing foot on two cubic Hermite segments split at ψ = 0.5 (step height h_s). Stance holds the wheel fixed relative to the hip at body height h_b. — [arXiv HTML](https://arxiv.org/html/2601.10723v1)
- Wheels are part of the gait library: a grounded wheel's nominal speed is v = −(v_x^cmd − d·ω^cmd)/R_wheel, with d the lateral offset of the wheel. Airborne wheels keep their previous speed. — [arXiv HTML](https://arxiv.org/html/2601.10723v1)
- Power predictor: takes the observation o_t and outputs a 3-vector of predicted power (one per gait) over about a 1 s horizon. It is trained in simulation alongside the policy. Architecture and loss are not given in the text. — [arXiv HTML](https://arxiv.org/html/2601.10723v1)
- Selection: gait i is sampled with probability ∝ exp(−p_est,i/τ), with τ annealed from high (exploration) to low (exploitation) during training. — [arXiv HTML](https://arxiv.org/html/2601.10723v1)
- Residual policy actor observation: ω (3), gravity (3), 12 leg joint positions, 16 joint velocities, an 18-dim "augmented gait info" block that includes per-leg phase, estimated planar velocity and base height (MLP estimator, history 6), command (3), and the previous two actions. Actions: phase residuals Δφ (4), foot-position residuals Δp_ee (12), wheel-speed residuals (4). Final foot targets go through IK and PD; wheels use PID. The critic is privileged (friction, restitution, wheel contact forces, disturbances). The paper gives the previous-action dimension as 22, which does not match the 20-dim action, an internal inconsistency in the paper. — [arXiv HTML](https://arxiv.org/html/2601.10723v1)
- Rewards (Table II): lin-vel x tracking exp(−4·err²) +2; lin-vel y +2; yaw +3; residual-action ‖a‖ −0.3; orientation ‖g_xy‖² −2; v_z² −2; ‖ω_xy‖² −0.05; ‖q̈‖² −2.5e−7; ‖τ‖² −1e−5; action smoothness −0.01; collisions −2; energy ‖τ·q̇‖² −1e−5. — [arXiv HTML](https://arxiv.org/html/2601.10723v1)
- Training: IsaacGym/legged_gym, 4096 envs, one RTX 4090, about 3 h, 4000 epochs, 20 s episodes, sim dt 1 ms, sim-to-sim in MuJoCo. The RL algorithm is not named in the text. — [arXiv HTML](https://arxiv.org/html/2601.10723v1)
- Results: up to 35% lower energy than fixed-gait approaches with comparable tracking (abstract). Push robustness (0.5 m/s push): Ours 100%, baseline 95.6%, PMTG 68.5%, without switching 84.3%, without nominal wheel velocity 96.5%. At 0.7 m/s pushes with lateral commands: Ours 91.7% vs baseline 26.5%. On hardware the robot stays in driving for forward motion and switches to trotting for yaw and lateral motion. Evaluation commands: v_x ±1, v_y ±0.7 m/s, ω ±0.7 rad/s. — [arXiv abs](https://arxiv.org/abs/2601.10723); [arXiv HTML](https://arxiv.org/html/2601.10723v1)
- Papers citing or following it: a Semantic Scholar citations query returned an empty list (0 indexed citations), and an OpenAlex cited-by query failed (HTTP 400). Web search surfaced only topically similar 2025–26 work, not confirmed citers: ATRos (2510.09980), "Energy-Efficient Quadruped Locomotion with Compliant Feet" (2605.14411, a similarity match on awesomepapers.io), and "Energy Prediction on Sloping Ground for Quadruped Robots" (2603.11963). — [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2601.10723/citations?fields=title,year,externalIds,venue); [search result listing](https://arxiv.org/pdf/2510.09980); [awesomepapers](https://awesomepapers.io/robotics/papers/2605.14411)

**MUJICA, "Multi-skill Unified Joint Integration of Control Architecture for Wheeled-Legged Robots" [V-arXiv]**
- Yuqi Li, Peng Zhai, Yueqi Zhang, Xiaoyi Wei, Quancheng Qian, Zhengxu He, Qianxiang Yu, Lihua Zhang. arXiv 2605.13058 (13 May 2026), no venue listed. — [arXiv](https://arxiv.org/abs/2605.13058)
- One fully proprioceptive policy holds omnidirectional moving, high-platform climbing and fall recovery, distinguished by "indicator variables" and trained jointly with DC-motor constraints modelled. A learned high-level skill selector picks the skill from proprioception only. Robot: Unitree Go2-W. — [arXiv](https://arxiv.org/abs/2605.13058)
- Gait representation: a discrete skill indicator in the observation. The encoding is not detailed on the abstract page. — [arXiv](https://arxiv.org/abs/2605.13058)

**AllGaits (Bellegarda, Shafiee, Ijspeert) [V-arXiv; venue U]**
- arXiv 2411.04787 (Nov 2024). The arXiv page lists no venue. Other papers cite it as ICRA 2025, which I did not verify on IEEE. — [arXiv](https://arxiv.org/abs/2411.04787); [citation as ICRA 2025](https://arxiv.org/pdf/2411.04787)
- One DRL policy modulates a CPG of abstract oscillators. A pattern-formation layer maps oscillator states to joint commands, with body height, swing clearance and foot offset setting style. Gaits are oscillator coupling patterns, selectable "instantaneously" at any speed. CoT is used to study the optimal gait per speed. Nine animal gaits are shown on hardware. — [arXiv](https://arxiv.org/abs/2411.04787)

**Humphreys & Zhou, "Learning to adapt through bio-inspired gait strategies for versatile quadruped locomotion" [V]**
- Nature Machine Intelligence 7, 1141–1153 (July 2025), DOI 10.1038/s42256-025-01065-z, arXiv 2412.09440, code at github.com/ihcr/learning_to_adapt. — [Nature](https://www.nature.com/articles/s42256-025-01065-z); [arXiv](https://arxiv.org/pdf/2412.09440); [GitHub](https://github.com/ihcr/learning_to_adapt)
- Structure: gait-selection policy π_G, a bio-inspired gait scheduler ("pseudo gait procedural memory"), and a locomotion policy π_L. The scheduler output β_L = [c_ref, p_x_ref, p_y_ref, p_z_ref] (16 values: contact references and foot-position references) is in π_L's observation. Eight gaits: stand, trot, run, bound, pronk, limp, amble, hop. Selection metrics: CoT, torque saturation τ%, external work, and contact-tracking error. Locomotion gait reward r_f = |c_err| + Σ‖p_i − p_i^ref‖² at weight −10. Robot: Unitree A1, blind. — [arXiv HTML v3](https://arxiv.org/html/2412.09440v3)

**Ding, Chen, Katz, Gan, "Towards Dynamic Quadrupedal Gaits: A Symmetry-Guided RL Hierarchy Enables Free Gait Transitions at Varying Speeds" [V-arXiv]**
- arXiv 2510.10455 (12 Oct 2025, revised Feb 2026), no venue stated. Robot: Unitree Go2. — [arXiv](https://arxiv.org/abs/2510.10455); [HTML v1](https://arxiv.org/html/2510.10455v1)
- Gait representation: an explicit clock sin(2πφ_i) for 4 legs, plus phase offsets θ, stance/swing ratio [β, 1−β] and command in a 52-dim observation. Gait parameters Γ = [θ_LH, θ_LF, θ_RF, θ_RH, v_x^cmd] come from a library (±0.02 offset noise), with a new gait sampled at t = 20 s. Gaits: trot, bound, half-bound, gallop. — [HTML v1](https://arxiv.org/html/2510.10455v1)
- Rewards: R = max{0, 1 + R_cmd + R_smooth + R_sym}. Temporal symmetry −0.15·Σ_i[E[I_swing](1−exp(−0.001‖f_i‖)) + E[I_stance](1−exp(−2‖v_i‖))]. Morphological symmetry −0.15(1−exp(−5·d)), where d is the joint difference between legs with equal phase offsets. Time-reversal is a phase flip for v_x^cmd < 0. CoT at 0.5 m/s: 1.10 (full) vs 1.25 (no time-reversal) vs 1.39 (no morphological term). — [HTML v1](https://arxiv.org/html/2510.10455v1)

**Yu et al., "Discovery of skill switching criteria for learning agile quadruped locomotion" [V-arXiv]**
- Wanming Yu, Fernando Acero, Vassil Atanassov, Chuanyu Yang, Ioannis Havoutis, Dimitrios Kanoulas, Zhibin Li. arXiv 2502.06676 (Feb 2025), no venue listed. — [arXiv](https://arxiv.org/abs/2502.06676)
- Separate expert policies (trot, bound, gallop, recovery) are learned with "the contact pattern incorporated into the reward terms". A high-level policy outputs weights over the experts (multi-expert blending). Switching distances to the goal are tuned in an outer CMA-ES loop. Robot: Unitree A1. — [arXiv](https://arxiv.org/abs/2502.06676); [search snippet on CMA-ES](https://pith.science/paper/2502.06676)

**Atasever et al., "Learning Gait-Aware Quadruped Locomotion with Temporal Logic Specifications" [V-arXiv]**
- Merve Atasever, Keyan Azbijari, Cagan Bakirci, Alfredo Reina Corona, Tolga Izdas, Jyotirmoy V. Deshmukh. arXiv 2607.00442 (Jul 2026, v2 Sep 2026). — [arXiv](https://arxiv.org/abs/2607.00442)
- Gaits are specified as parametric Signal Temporal Logic templates for three speed regimes (walking-trot, trot, bound), turned into dense PPO rewards through smooth robustness. Robot: Barkour in MuJoCo MJX. The abstract does not say whether STL state or a clock is fed to the policy. — [arXiv](https://arxiv.org/abs/2607.00442)

**Issa, Singh, Tsaritsin, Kolyubin, "Energy-Efficient Gait Adaptation via Hierarchical RL for Quadrupedal Locomotion Across Diverse Terrains" [V-arXiv]**
- arXiv 2610.10297 (7 Oct 2026), submitted to ICRA 2027. A low-frequency gait-adaptation policy minimizes CoT over a high-frequency joint policy. The learned hierarchy shifts from pace at low speed to trot at high speed. Robot: Unitree AlienGo. The gait representation is not described in the abstract. — [arXiv](https://arxiv.org/abs/2610.10297)

**Sajja, Khorshidi, Houben, Bennewitz, "End-to-End Multi-Task Policy Learning from NMPC for Quadruped Locomotion" [V-arXiv]**
- arXiv 2505.08574 (May 2025). One network trained on NMPC demonstrations of multiple behaviours, from raw proprioception, with "smooth gait switching" on Go1. The abstract does not say whether a gait or phase input is used. — [arXiv](https://arxiv.org/abs/2505.08574)

**Sulpice, Owaki, Hayashibe, "Footstep reward for energy-efficient quadruped gait generation and transition through deep RL" [V]**
- Advanced Robotics 39, 71–78 (2025), DOI 10.1080/01691864.2024.2442718. Proposes a "FootStep Reward" for energy-efficient gaits and transitions. The full method is behind a paywall and was not verified. — [T&F](https://www.tandfonline.com/doi/full/10.1080/01691864.2024.2442718); [Tohoku](https://tohoku.elsevierpure.com/en/publications/footstep-reward-for-energy-efficient-quadruped-gait-generation-an)

### Inferences
- Applicability of Yang 2601.10723 under our contract: the residual policy needs the 18-dim gait/phase block and a nominal IK gait generator in the loop, so the deployed form is NOT usable (we cannot add inputs, and a TorchScript actor cannot hold the clock). Transferable ideas: (i) the qualitative finding that energy-optimal behaviour is drive-forward and trot-for-yaw/lateral matches our sideways goal; (ii) the nominal wheel-speed formula v = −(v_x − d·ω)/R as a feed-forward or reward reference (our repo already has "wheel feed-forward" per commit 74b304e); (iii) a power-prediction head can be trained as an auxiliary or critic-side output without changing the actor input. Their speeds (≤1 m/s) are far below our 3.44 m/s target.
- AllGaits, Humphreys NMI and Ding 2510.10455 all put a phase, contact reference or CPG state in the observation, so they are usable only as teachers or reward designs, not as deployable actors under the contract. Their symmetry and contact-reference rewards can be reused as clock-free rewards if the phase reference is replaced by a self-referential one (e.g. diagonal-pair contact equality), which is an inference, not tested in these papers.
- MUJICA's skill indicator is an extra input, so it is not directly applicable. Its joint multi-skill training with motor-constraint modelling on a Go2-W (a 16-DoF wheeled quadruped very similar to ours) is relevant background.

### Gaps
- No verified paper was found that cites 2601.10723. Citation indices (Semantic Scholar) show 0 and Google Scholar was not reachable via the tools. The arXiv v1 date (Dec 2025) is after the IROS 2025 publication, so citations may not be indexed yet.
- The power-predictor architecture and loss in 2601.10723, and the numeric energy values behind "up to 35%", are only in figures or unstated.
- AllGaits' robot name and published venue were not verified on the arXiv abs page.

---

## Q2. Which methods produce periodic stepping WITHOUT a clock/phase observation at deploy time?

### Takeaway
Several verified 2024–2026 works get gaits and gait transitions with no clock in the observation. They rely on (a) energy/CoT-normalized rewards (Liang ICRA 2025; Patrizi 2026), (b) terrain plus history encoders (ETH Sci. Robot. 2024, background; ATRos 2025; FLORES RA-L 2026), (c) temporal filters of proprioception (Matsuzawa Go2-W 2026, EMA features), and (d) minimal contact-quality rewards (mjlab demo, informal). I found NO verified paper that distils a clock-conditioned quadruped teacher into a clock-free student. The closest are humanoid works that ablate or distil gait latents.

### Cited Findings

**Liang et al., "Adaptive Energy Regularization for Autonomous Gait Transition and Energy-Efficient Quadruped Locomotion" [V]**
- Boyuan Liang, Lingfeng Sun, Xinghao Zhu, Bike Zhang, Ziyin Xiong, Yixiao Wang, Chenran Li, Koushil Sreenath, Masayoshi Tomizuka. arXiv 2403.20001 (v2 Mar 2025), journal-ref ICRA 2025. — [arXiv](https://arxiv.org/abs/2403.20001)
- Observation: gravity, command v_x and ω_z, joint pos/vel, previous action, and the previous 30 time steps. There is NO clock, phase or gait reference. Output: 12 joint targets. — [HTML v2](https://arxiv.org/html/2403.20001v2)
- Reward: R = (R_motion + α_en·R_en)·exp(−R_aux). R_en = exp(−Σ|τ_i||q̇_i| / (σ_x|v_x| + σ_z|ω_z|)) with σ_x = 1000, σ_z = 500, α_en = 1.0. R_lin = exp(−‖v_xy − v̂_xy‖²/0.25); R_ang = 0.5·exp(−|ω_z − ω̂_z|²/0.25). Energy is distance-normalized (CoT-like), with absolute power so regeneration is not credited. — [HTML v2](https://arxiv.org/html/2403.20001v2)
- Emergent gaits on Go1 (real): four-beat walk ~0–0.4 m/s, two-beat walk ~0.4–1.1, trot ~1.1–1.7, fly-trot ≥ ~1.7 m/s. α_en = 0 gives bouncing at all speeds. α_en = 1.5 breaks tracking above ~1.9 m/s. — [HTML v2](https://arxiv.org/html/2403.20001v2)

**Patrizi et al., "RL-Augmented MPC for Non-Gaited Legged and Hybrid Locomotion" [V-arXiv; venue U]**
- Andrea Patrizi, Carlo Rizzardo, Arturo Laurenzi, Francesco Ruscelli, Luca Rossini, Nikos G. Tsagarakis. arXiv 2603.10878 (Mar 2026). A DOI 10.1109/LRA.2026.3675839 appears on the page, suggesting RA-L 2026 (not confirmed). — [arXiv](https://arxiv.org/abs/2603.10878)
- The RL agent outputs a base-twist reference plus one scalar χ per foot. χ < 0 injects a flight phase at a fixed MPC node (flight 0.8 s on Centauro, 0.6 s on the others). The paper states "no clock-based information is required as part of the observation". Platforms: a 50 kg quadruped (legged and wheeled), Unitree B2-W (~80 kg), Centauro (120 kg). — [HTML](https://arxiv.org/html/2603.10878)
- Rewards: tracking (w 1.0, κ 5.0), action rate (w 0.1), CoT (w 0.1), with positive joint power normalized by m·g·‖ξ_cmd‖. No explicit gait term. Centauro hybrid CoT ≈ 0.12 vs ≈ 0.35 legged-only. — [HTML](https://arxiv.org/html/2603.10878)

**Matsuzawa et al., "Long-Distance Real-World Navigation of the Legged-Wheeled Robot Go2-W Using Deep RL" [V-arXiv]**
- Takaaki Matsuzawa, Kiyoshi Irie, Tomoaki Yoshida, Taro Suzuki, Yoshitaka Hara, Masahiro Tomono. arXiv 2606.21387 (Jun 2026). About 2.8 km autonomous run in Tsukuba Challenge 2025. — [arXiv](https://arxiv.org/abs/2606.21387v1)
- No clock or gait-phase input, and no air-time or foot-lift reward. The flat-terrain policy shows periodic foot lifting combined with wheel rotation, which spreads hip load and reduces hip heating. Its input is the 57-dim base proprioception passed through two EMA filters (time constants 0.029 s and 0.144 s), for 171 dims. MLP 1024×256×128 ELU, no GRU. The authors attribute the periodic lifting to the EMA temporal context plus terrain and reward changes, with no ablation. — [HTML](https://arxiv.org/html/2606.21387v1)
- Flat-policy rewards: tracking_lin_vel 2.0, ang_vel 1.0, action_rate −0.015, ang_vel_xy −0.05, collision −1, dof_acc −5e−7, dof_pos_limits −10, leg_effort_std −0.03 (EMA w = 0.975, penalizes torque imbalance across legs), lin_vel_z −2, orientation −1, action_curvature −0.5. Action scale 0.25, wheel speed scale 6.0, Kp 40, Kd 1.0. Commands ±1.0 m/s x, ±0.5 y, ±0.5 rad/s. — [HTML](https://arxiv.org/html/2606.21387v1)
- The authors state they did not get thermal suppression and high traversal in a single policy. They used separate flat and rough policies. — [arXiv](https://arxiv.org/abs/2606.21387v1)

**ATRos (Sun, Ji, Qu, Wang, Zhang) [V-arXiv; workshop]**
- arXiv 2510.09980 (Oct 2025), a 4-page paper for the IROS 2025 wheeled-legged workshop. Robot: Unitree Go2W EDU (16 DoF), 50 Hz. — [arXiv](https://arxiv.org/abs/2510.09980)
- "Without giving predefined gait patterns". 57-dim proprioception (cmd, ω, gravity, 16 q, 16 q̇, 16 previous actions). A history encoder (PRPN) predicts body velocity and a latent. No clock. Leg action q_des = k_l·a + q_ref, wheel action = target velocity. Reward follows HIM plus wheel terms and an energy-aware power penalty, but no weights are given. — [HTML](https://arxiv.org/html/2510.09980)

**Cooke & Fisher (authors per search snippet, U), "Deep reinforcement learning of quadrupedal gaits without motion references: emergence of pace and other locomotion patterns"**
- Advanced Robotics 39(22), 1447–1462, published online 19 Nov 2025, DOI 10.1080/01691864.2025.2587837. It claims the first pace gait from pure RL without motion references, and finds that subtle environment changes strongly change the emergent gait. It warns that symmetric lateral gaits can be misclassified as trot or bound without footfall analysis. The full text was paywalled (403), so whether a clock was used is not verified. — [T&F](https://www.tandfonline.com/doi/full/10.1080/01691864.2025.2587837); [search snippets](https://www.tandfonline.com/doi/pdf/10.1080/01691864.2025.2587837)

**mjlab minimal-reward demo (informal source)**
- Kevin Zakka (mjlab author) reports vanilla RL in mjlab, with no imitation or AMP, using velocity tracking, upright torso, speed-adaptive joint regularization and contact quality (foot clearance, slip, soft landing). For the quadruped, he reports "a beautiful symmetric trot gait without explicitly optimizing for it" with one reward turned off. — [X post, 30 Oct 2025](https://x.com/kevin_zakka/status/1983991825158607127)

**UB tech report 2025-17 (not peer reviewed)**
- Gait-independent rewards with no predefined gait. It claims the first gait-independent foot-clearance reward, uses an air-time reward for natural appearance and a power reward for symmetry and efficiency, and uses contact states in place of phase. — [UB CSE tech report](https://cse.buffalo.edu/tech-reports/2025-17.pdf)

**Distillation and latent-gait leads (humanoid, not quadruped)**
- STRIDER (arXiv 2609.23483): Latent Distillation PPO merges walking and stepping experts into one multi-gait student. The student must infer the teacher latent from observations alone (DAgger plus RL plus latent alignment). Humanoid. — [arXiv](https://arxiv.org/pdf/2609.23483)
- Gait-Adaptive Perceptive Humanoid Locomotion (arXiv 2512.07464): a successive teacher-student scheme with an "STS w/o Gait: without the gait clock" ablation. — [arXiv](https://arxiv.org/pdf/2512.07464)
- Fault-Tolerant Locomotion with Adaptive Gait Timing (arXiv 2608.07328): a free-gait policy with joint targets only gave aperiodic, spurious contacts, versus their learnable gait-frequency action. History H = 1→2 helps a lot, and more history gives marginal gains. Uses explicit frequency, so it is a contrast case. — [arXiv](https://arxiv.org/pdf/2608.07328)

**Background (pre-2025, labelled as such)**
- Lee, Bjelonic, Reske, Wellhausen, Miki, Hutter, "Learning robust autonomous navigation and locomotion for wheeled-legged robots", Science Robotics 2024, arXiv 2405.01792. The CPG was removed from the action space, and "gait switching is learned without handcrafted heuristics like CPG or predefined gait sequences". The student uses a GRU. Actions are 12 joint positions plus 4 wheel velocities. — [arXiv HTML](https://arxiv.org/html/2405.01792); [arXiv](https://arxiv.org/abs/2405.01792)
- Fu et al., "Minimizing Energy Consumption Leads to the Emergence of Gaits in Legged Robots", CoRL 2021, arXiv 2111.01674. — [arXiv](https://arxiv.org/pdf/2111.01674)

### Inferences
- Under our contract (stateless actor, 6 frames ≈ 0.12 s of history at 50 Hz), the only clock-free mechanisms that need no new inputs are reward and terrain shaping (Liang, Patrizi CoT, Lee, mjlab) and the "body as oscillator" effect: joint positions and velocities in the 6-frame window already show where each leg is in its swing. A 6-frame window is far shorter than a 0.8–1.2 Hz gait period, so the policy cannot count time. Periodicity must come from a limit cycle through the dynamics, which the fault-tolerant-gait paper (H = 2 sufficient) and the Liang/Matsuzawa results suggest is feasible. This is my inference.
- Matsuzawa's EMA trick cannot be added (fixed input layout). Its rewards (leg_effort_std, action_curvature) are applicable as-is. The leg-load-balancing term is directly relevant to motor heating and payload.
- Liang's distance-normalized energy reward is directly applicable to our CoT goal and is the best-documented clock-free gait-transition mechanism. Use σ values scaled to our robot mass and speed (their σ_x = 1000 was set for Go1/ANYmal at ≤2 m/s).
- Clock-conditioned teacher → clock-free student distillation is plausible under our contract: the student sees only our 360-dim input, and DAgger/BC on teacher actions is standard in rsl_rl-style pipelines. But no quadruped paper validating it was found. The risk is that a 6-frame student cannot recover phase when the teacher's actions depend on a clock that is not observable from state (inference).

### Gaps
- No verified 2025+ quadruped paper that explicitly distils a clock- or phase-conditioned teacher into a clock-free student.
- No verified paper with an internal or latent oscillator inside a stateless MLP. All "internal CPG" methods found keep oscillator state outside the network or in the observation.
- Cooke & Fisher observation contents (clock or not) and author list are unverified (paywall).
- The exact mjlab reward code was not inspected in this research. It is in the mjlab repo per the X post and could be checked locally.

---

## Q3. Wheeled-legged robots: how do they decide when to roll vs step (obstacles, stairs, sideways), and with which rewards?

### Takeaway
Almost all wheeled-legged RL works report that rolling is the default and stepping appears only when needed: on stairs or steep slopes (ETH; ATRos stair ascent; FLORES after a stumble), to reorient or turn (Patrizi on B2-W/Centauro), for yaw and lateral motion (Yang 2601.10723, via energy prediction), to reduce motor heating (Matsuzawa Go2-W), or for fast evasion (AWARE on M20). The decision is usually emergent from tracking, CoT and torque penalties plus a terrain curriculum, not from a mode reward.

### Cited Findings
- ETH (background, Sci. Robot. 2024): the robot mostly drives and steps on uneven terrain. Stepping appears in simulation only on steep slopes at commands > 0.5 m/s. It trots on stairs and steep hills, uses an asymmetric creep-and-drive gait on large discrete obstacles, and uses the legs as active suspension on bumps. Peak flat speed is 5.0 m/s (hardware limit ~6.2–6.3 m/s). Mission CoT is 0.16, about 53% lower than ANYmal. Training commands: x ±2.5, y ±1.2 m/s, yaw ±1.5 rad/s. — [arXiv HTML](https://arxiv.org/html/2405.01792)
- ETH low-level rewards: velocity tracking (exp plus dot-product term, standing term at zero command), yaw tracking, base-motion penalty (v_z weight 1.25, roll/pitch rates 0.4), orientation, base height 0.55 ± 0.05 m, torque², joint velocity and acceleration (acc scaled 0.01), first and second differences of targets, knee soft limit, non-wheel body contact, survival +1. An alternative hierarchical design used a gait-tracking reward of 0.1 per foot matching a high-level contact target and was dropped for simplicity. A fixed CPG baseline (1 Hz, duty 0.5) kept stepping when unnecessary. — [arXiv HTML, supplementary](https://arxiv.org/html/2405.01792)
- Patrizi 2026 (B2-W, Centauro, 50 kg quadruped): policies mainly use wheels to track velocity, and stepping emerges to reorient before resuming rolling. On Centauro the ankle steering joints were disabled to encourage stepping. The only energy shaping is the CoT reward. — [HTML](https://arxiv.org/html/2603.10878)
- Yang 2601.10723 (wheeled Go1): energy prediction picks Driving for forward motion and Trotting for yaw and lateral. Removing switching drops push success from 100% to 84.3%. — [HTML](https://arxiv.org/html/2601.10723v1)
- ATRos (Go2W): mostly rolling on grass, wheels only on stair descent, combined wheel and leg motion on stair ascent, all without predefined gaits. — [HTML](https://arxiv.org/html/2510.09980)
- FLORES, "A Reconfigured Wheel-Legged Robot for Enhanced Steering and Adaptability" [V]: Zhicheng Song, Jinglan Xu, Chunxin Zheng, Yulin Li, Zhihai Bi, Jun Ma. arXiv 2507.22345, IEEE RA-L 11(6):7444–7451, June 2026. 16 DoF (front hip-yaw replaces hip-roll). HIM-based PPO, 53-dim obs × 13 frames (689 dims), no clock or mode flag. It drives on flat ground and transitions to walking after a stumble on stairs is sensed proprioceptively, then reverts to driving. Rewards: lin-vel 8.0, ang-vel 4.0, v_z −0.1, ω_xy −0.05, orientation −1, base height 2.0, static pose 5.0, dynamic pose 1.0, joint acc −2.5e−7, joint power −5e−5, torques −5e−5, action rate −0.01, smoothness −0.01. No wheel-usage or air-time term. Isaac Gym 4096 envs, ~18 h on an A100, MuJoCo validation. Speeds tested 0.5–1.5 m/s, lateral 0.5 m/s. — [arXiv abs](https://arxiv.org/abs/2507.22345); [HTML v2](https://arxiv.org/html/2507.22345v2)
- Matsuzawa Go2-W: wheeled driving concentrates load on the hips and heats them. The flat policy adds periodic foot lifting with rolling, and a leg_effort_std reward balances torque across legs. Motor temperature was not simulated. — [arXiv](https://arxiv.org/abs/2606.21387v1); [HTML](https://arxiv.org/html/2606.21387v1)
- AWARE, "Unleashing the Agility of Wheeled-Legged Robots for High-Dynamic Reflexive Obstacle Evasion" [V]: Yongen Zhao, Zihao Xu, Wenzhi Lu, Zhen Chu, Kailin Lyu, Hao Sun, Ce Hao. arXiv 2604.23761, RA-L 2026 (journal-ref). A threat-conditioned high-level policy switches low-level experts. It "autonomously discovers" rolling-, stepping- and hybrid-dominated evasions (forward lunge, lateral dodge). Real tests on the M20 platform. — [arXiv](https://arxiv.org/abs/2604.23761)
- Survey context: gait generation for wheeled-legged robots is hard because such systems have no counterpart in nature, which makes CPG-style periodic heuristics impractical. Older model-based mode switching relied on operator or heuristic rules. — [Ha, Lee, van de Panne et al., IJRR 2025 (arXiv 2406.01152)](https://journals.sagepub.com/doi/10.1177/02783649241312698)

### Inferences
- For our 10 cm steps and blind setup, the FLORES and ETH evidence suggests a single clock-free policy can learn "roll by default, step on stumble" from a terrain curriculum with steps plus standard penalties. FLORES used a 13-frame history versus our 6, so step detection may need to be more reactive (inference).
- For sideways motion, Yang (lateral/yaw → trot) and Patrizi (step to reorient) both indicate that stepping is the energy-favoured way to move laterally on non-steerable wheels. This argues for keeping lateral commands in training so stepping emerges, rather than forcing pure rolling.
- High-speed rolling (our 3.44 m/s) is only demonstrated in ETH's work (5 m/s). The other wheeled works stay ≤1.5 m/s, so their gait results may not transfer to our top-speed regime.

### Gaps
- No 2025+ paper found for LimX W1/TRON or DIABLO quadruped-style roll/step under RL (DIABLO and LimX are bipedal wheel-legged; a Frontiers 2026 MoE paper on Diablo exists but was not examined). No Swiss-Mile-branded 2025+ paper was found.
- AWARE and MUJICA reward details (full text) were not read.

---

## Q4. Concrete reward terms and training tricks reported (with numbers)

### Takeaway
The most reusable clock-free gait shaping terms are: distance-normalized energy (Liang, σ_x = 1000, σ_z = 500, α = 1), CoT penalty (Patrizi, w = 0.1), leg-effort balance (Matsuzawa, −0.03), action curvature (−0.5), torque² and power penalties (Yang −1e−5; FLORES −5e−5), symmetry rewards (Ding, −0.15, but phase-indexed), and contact-reference rewards (Humphreys −10, phase-indexed). Training scale is consistently 4096 envs, 4k–40k iterations, 50 Hz.

### Cited Findings
- Energy: R_en = exp(−Σ|τ||q̇| / (1000|v_x| + 500|ω_z|)), multiplicatively combined with motion reward and exp(−R_aux). — [Liang, HTML](https://arxiv.org/html/2403.20001v2)
- CoT penalty: positive joint power / (m·g·‖ξ_cmd‖), weight 0.1, κ 1.0. — [Patrizi, HTML](https://arxiv.org/html/2603.10878)
- Yang reward table (tracking +2/+2/+3, energy ‖τ·q̇‖² −1e−5, torque −1e−5, collision −2, residual −0.3). — [Yang, HTML](https://arxiv.org/html/2601.10723v1)
- Go2-W flat policy: leg_effort_std −0.03, action_curvature −0.5, dof_pos_limits −10, action_rate −0.015. Rough policy: slip −0.1, torque_limits −0.01. Domain randomization: friction 0.05–1.5, added mass −1 to +5 kg, latency 3–8 steps. 20k iterations flat, 40k rough. — [Matsuzawa, HTML](https://arxiv.org/html/2606.21387v1)
- FLORES: high tracking weights (8.0/4.0), base height 2.0, static pose 5.0, joint power −5e−5. — [FLORES, HTML v2](https://arxiv.org/html/2507.22345v2)
- Symmetry: temporal −0.15 (swing force, stance foot velocity), morphological −0.15, R clipped at max{0, 1 + Σ}. — [Ding, HTML v1](https://arxiv.org/html/2510.10455v1)
- Contact-reference reward weight −10 (|c_err| + foot-position error). — [Humphreys, HTML v3](https://arxiv.org/html/2412.09440v3)
- ETH: gait-tracking reward 0.1 per matched foot (dropped). Terrain curriculum keeps terrains with success rate between thresholds, using a genetic algorithm. — [Lee 2024, HTML](https://arxiv.org/html/2405.01792)
- Yang: gait-selection temperature τ annealed from high to low. — [Yang, HTML](https://arxiv.org/html/2601.10723v1)
- ATRos: 200 height-field terrains by difficulty, command space expanded over training. Domain randomization on mass, CoM, payload, motor strength, PD, latency, pushes. — [ATRos, HTML](https://arxiv.org/html/2510.09980)
- Trot-shaping reward (diagonal-pair synchrony when command ≠ 0) plus air-time, foot-contact and clearance rewards for blind Spot stairs. — [Oregon State thesis, Dec 2025](https://ir.library.oregonstate.edu/downloads/bv73c850z)

### Inferences
- A clock-free diagonal-trot reward fits our contract (it needs only contact flags at train time, which are privileged and not in the actor input). An example: reward when contact(FL) == contact(RR) and contact(FR) == contact(RL) while |v_cmd_y| or |ω_cmd| is large, gated off at high forward speed so rolling stays dominant. This combines the Oregon-State-style trot reward with Yang's "trot for lateral/yaw" finding (inference, not tested by any of these papers on wheels).
- Command-gated gait rewards (active only for lateral/yaw or on step terrain) are the most direct way to get "roll fast forward, step sideways" in one stateless policy. Liang's energy normalization by |v_x| and |ω_z| naturally penalizes stepping at high forward speed.

### Gaps
- No paper reports reward numbers for a wheeled quadruped at > 2 m/s with gait shaping, so weights for our 3.44 m/s regime must be tuned empirically.
- Per-term auxiliary weights in Liang (on their website) and the ETH low-level weights were not retrieved.
