# Blind (proprioception-only) terrain and contact awareness for legged and wheeled-legged RL locomotion (2025+)

Scope note: the target contract is DHAV-Hy, 16 DoF (12 position-controlled legs plus 4 velocity-controlled wheels), blind, 50 Hz. Actor input is joint pos/vel, gyro, gravity, command and last action, as a term-major history (currently 6 frames = 0.12 s). Output is 16 actions from a single TorchScript actor, trained with PPO in MuJoCo (mjlab/rsl_rl), and the critic may be privileged. "Applicable" below means usable without adding actor inputs or changing the term-major layout. History length may change.

Verification status: every arXiv id below was opened on arxiv.org (abstract or HTML) or found in a primary index during this session, unless marked UNVERIFIED. Background items marked [BACKGROUND] are pre-2025 and listed only for context.

## Q1. Which 2025+ papers achieve blind step/stair/curb climbing (legged or wheeled-legged), and what are the policy inputs, history and training setup?

### Takeaway
Only a handful of 2025-26 papers do blind step climbing on wheeled-legged robots. CTBC (wheeled biped) is the clearest recipe for a "wheel hits curb, lift the leg" behaviour. FLORES, ATRos and the Go2-W navigation paper show blind 13-24 cm stairs/steps on wheeled quadrupeds using short histories (1-12 frames) plus an asymmetric privileged critic. The strongest evidence that the privileged critic, not the history length, is the key ingredient still comes from Chamorro et al. (ICRA 2024). Their blind wheeled-legged step climbing used no history at all, and success collapsed to about 0% without privileged critic info.

### Cited Findings

#### Wheeled-legged (directly relevant robot class)

**CTBC: Contact-Triggered Blind Climbing for Wheeled Bipedal Robots with Instruction Learning and Reinforcement Learning.** Rankun Li, Hao Wang, Qi Li, Zhuo Han, Yifei Chu, Linqi Ye, Wende Xie, Wenlong Liao. arXiv:2509.02986 (v1 Sep 2025, v3 Feb 2026). No peer-reviewed venue listed. — [arXiv abs](https://arxiv.org/abs/2509.02986), [HTML](https://arxiv.org/html/2509.02986)
- Method: when a wheel touches an obstacle, a leg-lift motion is triggered. Training adds a feedforward reference trajectory to the policy action, and that trajectory is linearly annealed to zero, so the deployed policy runs without guidance. — [HTML](https://arxiv.org/html/2509.02986)
- Action: a_t = k_fb·a_π + k_ff(n)·a_ff(t), with a_ff(t) = A(1 − cos(2πt/T)) and T = 0.6 s. It is injected only into hip-pitch and knee-pitch at a 1:2 ratio and was originally designed for a 10 cm lift. The annealing is k_ff(n) = max(0, k0 − n·k0/N_ann). — [HTML](https://arxiv.org/html/2509.02986)
- Contact trigger, which gates rewards and the feedforward during training: the horizontal (xy) foot/wheel contact force from the simulator must exceed a threshold (30 N given as an example) in all 3 frames of a sliding window. If both wheels are in contact, the one with the larger force lifts first. — [HTML](https://arxiv.org/html/2509.02986)
- Actor obs: ang vel (3), projected gravity (3), joint pos (6), joint vel (8), last actions (8), all noised. Critic-only: lin vel (3), average contact forces (6), height scan (77). The paper states no history length. PPO with asymmetric actor-critic and an MLP state-estimation encoder. Trained in Isaac Gym, cross-checked in MuJoCo, run at 50 Hz on hardware. — [HTML](https://arxiv.org/html/2509.02986)
- Results (sim success %, 8/10/12/15/18/20/22 cm): CTBC 100/100/100/98/96/86/70. Without feedforward 96/96/96/92/80/58/38. Without contact trigger 62/60/56/46/18/2/0. Without both 46/34/28/8/4/0/0. Real hardware: Tron1 climbed 16 and 20 cm stairs; Cowarobot R0 (65 kg) climbed 5 and 7.5 cm steps zero-shot. The training curriculum ran 8 to 20 cm steps. — [HTML](https://arxiv.org/html/2509.02986)
- Applicable: all of it is train-time only (contact-gated rewards, annealed feedforward, privileged critic), and the actor contract is unchanged. This is the closest match to "lift a leg when the wheel hits a 10 cm curb".
- Not applicable: it is a biped (8 DoF), so a quadruped needs per-leg trigger logic and gait coordination.

**FLORES: A Reconfigured Wheel-Legged Robot for Enhanced Steering and Adaptability.** Zhicheng Song, Jinglan Xu, Chunxin Zheng, Yulin Li, Zhihai Bi, Jun Ma (HKUST-GZ). arXiv:2507.22345 (Jul 2025). The text calls itself a "letter", but no venue is named. — [arXiv HTML](https://arxiv.org/html/2507.22345v1)
- The robot drives by default. When a stumble on stairs is "detected through proprioceptive feedback" (implicitly, with no explicit detector), it switches to walking to climb, then goes back to driving. — [HTML](https://arxiv.org/html/2507.22345v1)
- Obs (53/frame): ang vel, gravity, command, 12 leg-joint position errors, 16 joint velocities, 16 previous actions. History is 12 frames, giving 689 dims in total. Uses a HIM (Hybrid Internal Model) encoder with PPO. — [HTML](https://arxiv.org/html/2507.22345v1)
- Rewards have no stumble, collision or clearance terms. Weights include lin-vel tracking 8.0, ang-vel 4.0, base height 2.0, static pose 5.0, dynamic pose 1.0, orientation −0.2. Real stairs up to 15 cm, qualitative only, with no success rates. — [HTML](https://arxiv.org/html/2507.22345v1)
- Applicable: its 16-DoF obs layout is almost identical to ours. It shows a 12-frame HIM history is enough for blind stumble-then-step on 15 cm stairs.
- Not applicable: the reconfigurable steering hardware.

**ATRos: Learning Energy-Efficient Agile Locomotion for Wheeled-legged Robots.** Jingyuan Sun, Hongyu Ji, Zihan Qu, Chaoran Wang, Mingyu Zhang. arXiv:2510.09980 (Oct 2025). No venue listed. — [arXiv HTML](https://arxiv.org/html/2510.09980v1)
- Robot: Unitree Go2W (16 DoF). Proprioceptive obs is 57-dim (cmd, ang vel, gravity, joint pos/vel, previous action). A "Predictive Response Policy Network" encodes history H (value not given) into estimated body velocity plus a latent. The critic is privileged. — [HTML](https://arxiv.org/html/2510.09980v1)
- Real 13 cm outdoor stairs: it ascended with combined wheel and leg motion, including backwards, and descended on wheels only. No success rates and no push tests are reported. — [HTML](https://arxiv.org/html/2510.09980v1)
- Applicable: a concurrent velocity estimator plus latent, which is the same contract class as ours. Energy-aware rewards.
- Not applicable: few quantitative step results.

**Long-Distance Real-World Navigation of the Legged-Wheeled Robot Go2-W Using Deep Reinforcement Learning.** Takaaki Matsuzawa, Kiyoshi Irie, Tomoaki Yoshida, Taro Suzuki, Yoshitaka Hara, Masahiro Tomono. arXiv:2606.21387 (Jun 2026). No venue listed. — [arXiv abs](https://arxiv.org/abs/2606.21387), [HTML](https://arxiv.org/html/2606.21387v1)
- Obs: joint pos (16), joint vel (16), ang vel, projected gravity, command, previous actions (16), 57 dims in total, which is essentially our contract. The rough-terrain policy uses current plus 1 past frame (114 dims). The flat policy instead uses two EMA filters of the observation (τ = 0.029 s and 0.144 s), 171 dims, which the authors say capture periodic foot lifting. — [HTML](https://arxiv.org/html/2606.21387v1)
- MLP 1024-256-128 (ELU), asymmetric actor-critic. The privileged critic gets 374 terrain heights, lin vel, friction, mass and latency. DR covers friction 0.05-1.5, added mass −1 to +5 kg, and latency 3-8 steps. Legs are position-controlled and wheels velocity-controlled (scale 4.0 rough, 6.0 flat). — [HTML](https://arxiv.org/html/2606.21387v1)
- Results: the rough policy climbed single steps up to 24 cm and a 13 cm staircase, up and down. The flat policy managed 10 cm steps but not the 13 cm stairs. The robot completed a 2.8 km Tsukuba Challenge 2025 route with stairs. A leg_effort_std reward (−0.01/−0.03) spreads load to avoid hip overheating. Collision weight is −1.0. There is no stumble term. — [HTML](https://arxiv.org/html/2606.21387v1)
- Applicable: same 16-DoF position-plus-wheel-velocity contract, and blind 24 cm steps with only 2 frames show that the privileged critic and terrain curriculum carry most of the load.
- Not applicable: the EMA inputs would add new observation terms (see Q4), and policy switching was manual.

**Reinforcement Learning for Blind Stair Climbing with Legged and Wheeled-Legged Robots.** S. Chamorro, V. Klemm, M. de la Iglesia Valls, C. Pal, R. Siegwart. ICRA 2024, arXiv:2402.06143. [BACKGROUND, 2024, but the key wheeled-legged reference.] — [arXiv HTML](https://arxiv.org/html/2402.06143)
- Actor: ang vel, gravity, goal direction, heading error, height command, a boolean "stair mode" flag, joint pos/vel, last action. There is no history and no recurrence. The asymmetric critic gets lin vel, base height, goal position, a 1.6×1.0 m height grid, wheel contact forces and friction. — [HTML](https://arxiv.org/html/2402.06143)
- Success rate (%) at 14/18/22/26/30 cm steps, with 2000 trials per robot:
  - ANYmal-on-wheels (quadruped mode), bool on: 93.2/93.8/90.2/61.1/18.7.
  - Without privileged critic: 0.3/0/0/0/0.
  - Go1, without privileged critic: 15.4/12.9/8.8/3.9/1.0.
  — [HTML](https://arxiv.org/html/2402.06143)
- Friction trick: if friction is too high, wheeled-legged robots learn to climb by wheel grip against the step face, which does not transfer to hardware because of unmodeled tyre slip. Real Ascento slipped, then inferred the step and lifted its leg, climbing 15 cm. — [HTML](https://arxiv.org/html/2402.06143); [search summary of the same paper](https://arxiv.org/pdf/2402.06143)
- Curriculum: game-inspired (Rudin), with promotion inside 20 cm of the goal and demotion beyond 50 cm. Rewards: position 10.0, stall penalty 1.0, face-goal 0.1. — [HTML](https://arxiv.org/html/2402.06143)

#### Legged quadrupeds / general blind policies (2025-26)

**VPIES: Variational Privileged Information Encoder as Scaffold for Legged Locomotion Learning.** Yubiao Ma, Han Yu, Kai Guo, Boyang Xing, Xuemei Ren, Dongdong Zheng. IEEE RA-L vol. 11 no. 4, pp. 5119-5126, published 20 Feb 2026, DOI 10.1109/LRA.2026.3666686. This is the "Ma et al. RA-L 2026" paper. No arXiv version found, and OpenAlex lists it as not open access. — [IEEE Xplore](https://ieeexplore.ieee.org/document/11403985/), [OpenAlex](https://api.openalex.org/works/doi:10.1109/LRA.2026.3666686)
- Single-stage RL. Privileged states are encoded into a variational latent that guides exploration, and adaptive KL-annealing removes this "scaffold" so deployment needs no privileged info. A dual-timescale proprioceptive history encoder pairs short-horizon reactive control with long-horizon phase-consistent adaptation. — [OpenAlex](https://api.openalex.org/works/doi:10.1109/LRA.2026.3666686)
- Results: lower velocity-tracking error and about 20% better out-of-distribution robustness than strong baselines in sim. Higher terrain success on a real Go2, and stable stair climbing on a G1 humanoid. — [OpenAlex](https://api.openalex.org/works/doi:10.1109/LRA.2026.3666686)
- Applicable: single network, train-time scaffold, proprioception only, all compatible. The dual-timescale idea maps onto "longer history, split into a short recent window and a long window".
- Exact short and long window lengths and the encoder type could not be retrieved (paywalled). See Gaps.

**SleepWalking (SWAQ): Privileged Representation Shaping for End-to-End Blind Locomotion in Legged Robots.** Zheng Pan, Tenghui Wang, Peilin Li, Shiyu Zhou, Hao Sun, Yan Ma, Liang Yu, Liang He. arXiv:2608.30883 (Aug 2026). No venue listed. — [arXiv abs](https://arxiv.org/abs/2608.30883), [HTML](https://arxiv.org/html/2608.30883)
- Actor is a single-layer LSTM(256) over the full history, followed by an MLP. A training-only auxiliary decoder reconstructs the next-step lin vel, the noise-free observation and a terrain height scan. Loss is PPO plus λ·‖W(y−ŷ)‖². — [HTML](https://arxiv.org/html/2608.30883)
- Results (peak mean terrain level, stair steps 0-0.25 m): SWAQ 5.54, DWAQ 4.82, blind PPO-MLP 4.15, causal Transformer (16×50 window) 4.49, height-map PPO-LSTM 5.89. SWAQ uses 44% fewer MACs than DWAQ. On real hardware a Go1 climbed 13 cm stairs, qualitative only. — [HTML](https://arxiv.org/html/2608.30883)
- Applicable: an auxiliary reconstruction head is train-time only, and the deployed actor is history to action.
- Not applicable: the LSTM actor changes the TorchScript actor to a recurrent one (it needs hidden state), so it may break the "single network / term-major history" contract. A history-MLP or 1D-CNN with the same auxiliary loss is the compatible variant.

**MoE-Loco: Mixture of Experts for Multitask Locomotion.** Runhan Huang, Shaoting Zhu, Yilun Du, Hang Zhao. IROS 2025, pp. 14218-14225, arXiv:2503.08564. — [arXiv](https://arxiv.org/abs/2503.08564), [code](https://github.com/hrh6666/MoE-Loco)
- A blind proprioceptive policy on a Go2 that covers bars, pits, stairs, slopes and baffles. Its mixture-of-experts structure reduces multitask gradient conflict. Real stairs tested at 5-15 cm, up and down. — [arXiv HTML](https://arxiv.org/html/2503.08564v1)
- Applicable: MoE inside a single actor is still one TorchScript network. It may help one policy combine high-speed rolling with step climbing.
- Follow-up, arXiv:2602.00678 (Go2): 30 cm obstacles and 15.5 cm tile stairs at μ = 0.38. — [arXiv HTML](https://arxiv.org/html/2602.00678v4)

**TAR: Teacher-Aligned Representations via Contrastive Learning for Quadrupedal Locomotion.** Amr Mousa, Neil Karavis, Michele Caprio, Wei Pan, Richard Allmendinger. IROS 2025, pp. 11669-11676, arXiv:2503.20839. — [arXiv](https://arxiv.org/abs/2503.20839)
- A proprioceptive student is aligned to the privileged teacher by contrastive learning. Reported: about 40% average improvement over baselines on OOD, peak performance about 2× faster, and the student surpasses the teacher. History length and encoder were not stated on the abstract page. — [arXiv](https://arxiv.org/abs/2503.20839)

**Rough terrain navigation for a quadruped robot using deep reinforcement learning-based blind locomotion control and a stuck-escape strategy.** K. Irie, T. Yoshida, T. Matsuzawa, T. Suzuki, Y. Hara, M. Tomono. Advanced Robotics 39(18), 2025, DOI 10.1080/01691864.2025.2561643 (ICRA 2024 QRC). — [T&F](https://www.tandfonline.com/doi/full/10.1080/01691864.2025.2561643), [author manuscript PDF](https://www.furo.org/irie/papers/ar_qrc2024.pdf)
- Blind Go2. Obs is 45-dim (gravity, ang vel, joint pos/vel, previous actions, command), and the foot contact sensors are deliberately not used. MLP 128-256-128, asymmetric critic: 187 terrain heights, lin vel, friction, mass, payload and delay. — [manuscript](https://www.furo.org/irie/papers/ar_qrc2024.pdf)
- Temporal information comes from 3 EMAs of the observation with different α, concatenated into 180 dims. This "improved performance on handling steps" compared with a single-frame obs. — [manuscript](https://www.furo.org/irie/papers/ar_qrc2024.pdf)
- Stuck detection and escape: see Q3.

**PROBE: Proprioceptive Obstacle Detection and Estimation while Navigating in Clutter.** Dhruv Metha Ramesh, Aravind Sivaramakrishnan, Shreesh Keskar, Kostas E. Bekris, Jingjin Yu, Abdeslam Boularias. arXiv:2505.11848 (May 2025). — [arXiv](https://arxiv.org/abs/2505.11848)
- A Transformer maps a history of applied torques and whole-body motion to the presence, size and SE(2) pose of occluded rectangular obstacles. Tested in Isaac Gym and on a real Go1. History length was not stated in the abstract. — [arXiv](https://arxiv.org/abs/2505.11848)
- Applicable: idea only, as a supervised obstacle head from proprioceptive history. Torque is not in our actor obs, but the position error (q_target − q) is computable from the last action and joint pos already in the history.

**LocoFormer: Generalist Locomotion via Long-context Adaptation.** Min Liu, Deepak Pathak, Ananye Agarwal. CoRL 2025, arXiv:2509.23745. — [arXiv](https://arxiv.org/abs/2509.23745)
- A Transformer-XL with segment recurrence. With 6 layers × 128-step segments, memory reaches about 896 steps (about 18 s at 50 Hz). It controls unseen legged and wheeled robots, survives weight changes and motor failures, and shows emergent cross-episode adaptation. — [arXiv](https://arxiv.org/abs/2509.23745); [details via search snippet of PDF](https://arxiv.org/pdf/2509.23745)
- Not applicable: heavy recurrent context, unsuitable for our TorchScript MLP-history contract.

**Proprioceptive Force Estimation for Quadruped Locomotion and Human-Robot Interaction.** Run Wang, Xu Yang, Alapati Tuerxun, Yilin Mo. arXiv:2609.34222 (2026). — [arXiv](https://arxiv.org/abs/2609.34222v1)
- An estimator trained jointly with the policy predicts external force, velocity and a latent from a short history. Force RMSE is 1.44-2.83 N in sim, and on a Go1 it carried an 8.5 kg payload, beyond the 70 N training limit. — [arXiv](https://arxiv.org/abs/2609.34222v1)
- Applicable: an explicit external-force head, relevant to the 250 N push and 10 kg payload. As an internal estimator of the single network it adds no inputs.

#### Not applicable but often confused

**AWARE: Unleashing the Agility of Wheeled-Legged Robots for High-Dynamic Reflexive Obstacle Evasion.** Yongen Zhao et al. RA-L 2026, arXiv:2604.23761. — [arXiv](https://arxiv.org/abs/2604.23761)
- Hierarchical, threat-conditioned evasion (lunges and lateral dodges) on a DEEP Robotics M20. It implies threat perception, so it is not blind, and the abstract does not specify the sensing modality.

**Stand, Walk, Navigate (arXiv:2510.23902)** — [arXiv HTML](https://arxiv.org/html/2510.23902v1)
- A low-cost wheeled quadruped tested in simulation only. Its blind locomotion did worst on discrete terrain, which the authors attribute to having no exteroception.

#### [BACKGROUND] pre-2025 foundations, brief
- CTS: Concurrent Teacher-Student RL (RA-L 2024, arXiv:2405.10830). Teacher and student are trained concurrently, and the proprioceptive encoder regresses onto the privileged encoder. After stumbling on a step, the robot "quickly lifts its right front leg". — [arXiv](https://arxiv.org/pdf/2405.10830)
- SLR (arXiv:2406.04835): no privileged info; a 10-step history gives a 20-d latent; indoor and outdoor stairs. — [arXiv HTML](https://arxiv.org/html/2406.04835v2)
- Ji et al., Concurrent Training of a Control Policy and a State Estimator (RA-L 2022, arXiv:2202.05481): an estimator outputs lin vel, foot height and per-foot contact probability, and explicit foot-clearance estimation raised real foot clearance. — [arXiv](https://arxiv.org/pdf/2202.05481)
- RMA (arXiv:2107.04034), DreamWaQ (ICRA 2023), HIM/HIMLoco, Lee et al. Science Robotics 2020 (TCN teacher-student): cited as the base lineage in [SLR](https://arxiv.org/html/2406.04835v2) and the [Buffalo TR 2025-17](https://cse.buffalo.edu/tech-reports/2025-17.pdf).

### Inferences
- For our contract, the most transferable recipe for 10 cm curbs is: Chamorro/Go2-W style asymmetric critic with a height scan and contact forces, plus a step and stair curriculum, plus CTBC-style contact-gated lift rewards and an annealed hip/knee feedforward. All of it is train-time, so the actor I/O is unchanged.
- Blind step heights with 1-12 frames of history (Go2-W 24 cm single step, FLORES 15 cm, ATRos 13 cm) suggest that 6 frames is not the main blocker for 10 cm. Reward design, the privileged critic and friction randomisation matter more.

### Gaps
- No 2025+ wheeled-legged quadruped paper reports success-rate tables per step height with a blind policy. CTBC (biped) and Chamorro (2024) are the only per-height tables found.
- The DHAV-Hy robot itself appears in no paper.

## Q2. How do they detect contact events or obstacles from proprioception, and is it explicit (supervised estimator head) or implicit (latent)?

### Takeaway
At deployment, almost every blind policy detects contact implicitly: an unexpected joint-position error, a velocity drop or an IMU change shows up in the history and is decoded by the latent or MLP. Explicit sensing is used at train time, as simulator contact forces in rewards or triggers, and optionally as supervised auxiliary heads: velocity, contact probability, foot height, terrain scan, external force or obstacle pose. Explicit heads help representation quality but are not used as gates at runtime.

### Cited Findings
- CTBC uses sim xy contact force > ~30 N over 3 consecutive frames as a training-time trigger. The deployed policy reacts from proprioception alone. — [CTBC HTML](https://arxiv.org/html/2509.02986)
- In FLORES, stair-stumble detection is implicit, with no detector described, through a HIM latent over 12 frames. — [FLORES](https://arxiv.org/html/2507.22345v1)
- In Chamorro et al., the robot "infers the step from its proprioceptive state" after wheel slip. There is no history and no estimator, only an implicit MLP mapping, plus privileged wheel contact forces in the critic. — [Chamorro HTML](https://arxiv.org/html/2402.06143)
- Ji et al. 2022 [BACKGROUND] trains an explicit concurrent estimator for per-foot contact probability. Contact is detected "when the joint abruptly stops by impacts with the ground", alongside lin vel and foot height. — [arXiv:2202.05481](https://arxiv.org/pdf/2202.05481)
- SLR argues that foot height and foot contact estimates give limited terrain differentiation compared with a learned latent. — [SLR](https://arxiv.org/html/2406.04835v1)
- SWAQ uses an explicit auxiliary reconstruction of next-step lin vel, noise-free obs and a terrain height scan. The decoded quantities stay linearly decodable through the policy head up to the last layer. It does not reconstruct contact force or friction. — [SWAQ abs](https://arxiv.org/abs/2608.30883), [HTML](https://arxiv.org/html/2608.30883)
- ATRos uses an explicit velocity estimate plus an implicit latent (PRPN). — [ATRos](https://arxiv.org/html/2510.09980v1)
- PROBE uses an explicit supervised obstacle head: a Transformer reads torque and motion history and outputs obstacle presence, dimensions and SE(2) pose. — [PROBE](https://arxiv.org/abs/2505.11848)
- Proprioceptive Force Estimation uses an explicit supervised head for external force and velocity, plus a latent, from a short history. — [arXiv:2609.34222](https://arxiv.org/abs/2609.34222v1)
- Irie et al. use explicit, hand-coded stuck detection: leg-odometry speed |v_odom| below a threshold for 2 s. Leg odometry is v(l) = −J(q)q̇ − ω×fk(q), averaged over legs in contact. — [manuscript](https://www.furo.org/irie/papers/ar_qrc2024.pdf)
- Resilient Legged Local Navigation (ICRA 2024) [BACKGROUND]: when the policy collides with an unseen obstacle, it commands backward plus large lateral velocity, and this still works fully blind. — [ar5iv 2310.03581](https://ar5iv.labs.arxiv.org/html/2310.03581)
- Fu et al. CVPRW 2022 [BACKGROUND]: a "safety advisor" predicts collision probability from proprioception, and a probability above 0.5 adds an obstacle to the cost map. — [CVF](https://openaccess.thecvf.com/content/CVPR2022W/MULA/papers/Fu_Coupling_Vision_and_Proprioception_for_Navigation_of_Legged_Robots_CVPRW_2022_paper.pdf)

### Inferences
- Under our contract the deployable signals are the joint-position tracking error (last action target minus joint pos; for wheels, commanded versus measured wheel velocity, which is the most direct "wheel blocked by curb" cue), a sudden forward deceleration (only indirectly visible through joint velocities and pitch rate), and gyro and gravity spikes. All of these are already in the history.
- A cheap explicit addition is an auxiliary head in the training graph, which can be stripped from the exported actor. It would predict per-wheel horizontal contact or "wheel blocked", per-foot contact probability, base lin vel and a local height sample. This follows Ji et al. and SWAQ.

### Gaps
- No 2025+ paper was found that quantifies which proprioceptive channel (position error, wheel-velocity error, IMU) carries the collision signal, for example by saliency or ablation, on a wheeled robot.

## Q3. What reward terms or curricula teach "reflex" behaviour after an unexpected collision, with weights and results?

### Takeaway
Three patterns recur. The first is a stumble penalty, an indicator that fires when horizontal contact force exceeds 4-5× vertical, weighted −1 to −2. The second is contact-gated lift rewards (CTBC): air time, contact number and clearance rewards switched on only after wheel-obstacle contact, together with an annealed feedforward lift. The third is stall or stuck handling, either via a stall penalty in the reward (Chamorro) or an external randomized escape (Irie). CTBC's ablation gives the cleanest quantitative evidence: without the contact trigger, 20 cm success drops from 86% to 2%.

### Cited Findings
- CTBC weights:
  - Contact-gated terms, active only on wheel-obstacle contact: target-position tracking 0.8, feet air time 2.0, feet contact number 2.0, feet clearance 2.0.
  - Regularisation and style: collision −50.0, feet contact forces −5.0, opposite base velocity −40.0, orientation −12.0, base height −20.0, wheel spin −5.0.
  — [CTBC HTML](https://arxiv.org/html/2509.02986)
- CTBC ablation at 20 cm: full method 86%, without contact trigger 2%, without feedforward 58%. At 10 cm the figures are 100%, 60% and 96%. — [CTBC HTML](https://arxiv.org/html/2509.02986)
- Feet-stumble penalty in MARG (arXiv:2509.20036, quadruped, not blind): any(‖f_xy‖ > 4|f_z|), weight −1.0, alongside feet air time 1.0. — [MARG](https://arxiv.org/pdf/2509.20036)
- Feet-stumble in ULC (arXiv:2507.06905, humanoid): −2.0·Σ_i 𝕀(‖f_xy,i‖ > 5|f_z,i|). — [ULC](https://arxiv.org/pdf/2507.06905)
- FR-Net (arXiv:2509.11504) uses a continuous knee horizontal-force penalty Σ‖f_xy‖ to avoid rolling moments against vertical surfaces on stairs. — [FR-Net](https://arxiv.org/pdf/2509.11504)
- Chamorro et al. include a stall penalty (weight 1.0), position reward 10.0 and a terrain curriculum. They also limit friction randomisation so that "grip the step face with the wheel" does not become the learned strategy. — [Chamorro HTML](https://arxiv.org/html/2402.06143)
- Irie et al. use stuck detection (leg-odometry speed below a threshold for 2 s) followed by random discrete velocity commands from {min, 0, max} on vx, vy and ω, each held 0.3 s until odometry shows movement. "Random Choice" escaped faster than "Random Uniform", which needed an average of 209 s. Rewards include collision −1.0 (−5.0 for stationary), slip −0.1 to −1.0 and feet-contact-count terms. — [manuscript](https://www.furo.org/irie/papers/ar_qrc2024.pdf)
- Go2-W: collision −1.0, slip −0.1, leg_effort_std −0.01/−0.03. There is no stumble term, yet it still climbed 24 cm single steps blind. — [Go2-W HTML](https://arxiv.org/html/2606.21387v1)
- FLORES has no stumble, collision or clearance terms and still climbed 15 cm stairs, qualitatively. — [FLORES](https://arxiv.org/html/2507.22345v1)
- Humanoid omnidirectional stairs (arXiv:2603.07928) adds a dense "unsafe-stepping" penalty, a foot-collision term plus an edge-contact term, which gives continuous feedback before hazardous footsteps. — [arXiv HTML](https://arxiv.org/html/2603.07928v1)

### Inferences
- For DHAV-Hy, a CTBC-style "wheel-face contact" gate fits naturally. During training, compute the per-wheel horizontal contact force from MuJoCo. When it exceeds a threshold (for example 30 N for 3 frames), enable clearance, air-time and forward-progress rewards for that leg, optionally adding a decaying hip/knee lift feedforward to that leg's action. In parallel, add a mild stumble indicator penalty (ratio 4-5, weight about −1). The reward uses privileged sim data, which the contract allows. Weights should be retuned because CTBC is a biped with a different reward scale.
- An external stuck-escape (Irie) is outside the single-network contract unless the evaluation harness allows command changes. A learned alternative is a stall-gated clearance reward: when the commanded speed is above zero, measured speed is near zero and contact is horizontal, reward foot height.

### Gaps
- No 2025+ paper was found that reports a "lift-on-face-contact" reward specifically for a wheeled quadruped with numerical weights. CTBC (biped) is the closest.
- No ablation of stumble-penalty weight against success rate was found.

## Q4. What history length is needed, and what do long histories (50+ frames, dual-timescale) gain?

### Takeaway
The evidence is mixed. Several 2025-26 works reach 13-24 cm blind steps with 1-12 frames, and two ablations find diminishing or even negative returns beyond about 5 frames for flat tracking. Long-context and recurrent models (VPIES dual-timescale, SWAQ LSTM, DWAQ 10×50, LocoFormer about 900 steps) mainly buy robustness: out-of-distribution adaptation (about 20% in VPIES), terrain level (+15% over DWAQ in SWAQ) and dynamics changes such as payload or motor failure. A two-timescale design (short reactive window plus long slow summary) is the 2026 pattern.

### Cited Findings
- History lengths in the literature, short end:
  - Go2-W: rough policy uses 2 frames and still climbs 24 cm. The flat policy uses EMA filters with τ = 0.029 and 0.144 s. — [Go2-W HTML](https://arxiv.org/html/2606.21387v1)
  - Irie: 3 EMAs of the observation improved step handling compared with a single frame. — [manuscript](https://www.furo.org/irie/papers/ar_qrc2024.pdf)
  - FLORES: 12 frames (0.24 s at 50 Hz). — [FLORES](https://arxiv.org/html/2507.22345v1)
  - SLR: 10 frames. — [SLR](https://arxiv.org/html/2406.04835v2)
  - A wheel-legged contrastive history paper (MDPI Machines 2026): H = 5. — [search snippet, Machines 14(5):568](https://doi.org/10.3390/machines14050568)
- History lengths in the literature, long end:
  - SWAQ baselines: causal Transformer 16×50 window, DWAQ 10×50. — [SWAQ HTML](https://arxiv.org/html/2608.30883)
  - TCN with T = 100 (arXiv:2605.01227). — [search snippet of PDF](https://arxiv.org/pdf/2605.01227)
  - ULT horizon 24. — [ULT](https://arxiv.org/html/2503.08997v1)
- Ablations:
  - Fault-tolerant gait timing (arXiv:2608.07328, Kyon) tested H ∈ {1, 2, 3, 5, 7}. The largest gain came from H = 1 to 2, with small gains after. — [search snippet of PDF](https://arxiv.org/pdf/2608.07328) (UNVERIFIED beyond snippet)
  - PALA (ACM): MLP-5 beat MLP-25 and MLP-50 on tracking reward at equal latent size, so very long histories may hurt. — [ACM DL](https://dl.acm.org/doi/10.1145/3772429.3772430) (UNVERIFIED beyond snippet; authors and venue not checked)
- VPIES: the dual-timescale encoder (short reactive plus long phase-consistent) together with the variational scaffold gives about 20% OOD robustness and lower tracking error than baselines. — [OpenAlex](https://api.openalex.org/works/doi:10.1109/LRA.2026.3666686)
- SWAQ (LSTM, unlimited history) versus causal Transformer (16×50) versus blind MLP: terrain levels 5.54, 4.49 and 4.15, while DWAQ (10×50) reached 4.82. A long explicit window alone (Transformer) was worse than a recurrent model with privileged reconstruction. — [SWAQ HTML](https://arxiv.org/html/2608.30883)
- LocoFormer: about 896-step memory enables cross-episode adaptation and robustness to weight changes and motor failure. — [arXiv](https://arxiv.org/abs/2509.23745)
- The Friction-Aware wheeled-legged paper notes that proprioceptive history needs the robot to experience the situation first, and adds response delay. — [arXiv:2409.09845](https://arxiv.org/html/2409.09845v2)

### Inferences
- For curb impact, the reflex window is short: impact to lift happens in roughly 0.1-0.3 s, and CTBC's lift trajectory lasts 0.6 s. A 6-frame (0.12 s) window can see the impact but may not hold a "currently stepping over" state through the whole lift. Extending to about 10-15 frames (0.2-0.3 s, FLORES-like) is the low-risk change.
- For the 10 kg payload and terrain-friction adaptation, a longer slow context helps (VPIES, LocoFormer). The contract-compatible way is a longer term-major history (for example 50 frames, 1 s) fed to a 1D-CNN or two-branch encoder inside the actor. One branch takes the last ~5 frames and the other a strided or pooled long window, which mimics a dual-timescale design without recurrence.
- EMA inputs (Irie, Go2-W) would be new observation terms and probably violate the layout rule. A strided long history gives similar information.

### Gaps
- VPIES's exact short and long window lengths and encoder types could not be retrieved; IEEE Xplore was not readable.
- No 2025+ paper ablates history length specifically for step or curb climbing success.

## Q5. How do they evaluate (success rate on step heights, falls, push recovery)?

### Takeaway
Evaluation is mostly per-step-height success-rate tables in sim (CTBC, Chamorro), curriculum terrain level (SWAQ), and qualitative real-world stair runs. Wheeled-legged papers rarely report push tests or fall rates. Long-duration field runs (Go2-W, 2.8 km) and stuck-recovery counts (Irie) are used instead.

### Cited Findings
- CTBC: sim success at 8-22 cm steps with ablations, plus real stair and hole tests on two robots. — [CTBC HTML](https://arxiv.org/html/2509.02986)
- Chamorro: 2000 trials per robot, success defined as ending within ±20 cm of the goal, at 14-30 cm. Heights above the training range are flagged. — [Chamorro HTML](https://arxiv.org/html/2402.06143)
- SWAQ: peak mean terrain level, inference MACs and v_x tracking error. Real Go1 13 cm stairs with first-contact and completion times, but no success statistics. — [SWAQ HTML](https://arxiv.org/html/2608.30883)
- Go2-W: maximum single-step height (24 cm), staircase up and down, motor temperature over time (84-85 °C with the manufacturer controller against about 60 °C with the RL flat policy), and six full Tsukuba runs with interventions logged. — [Go2-W HTML](https://arxiv.org/html/2606.21387v1)
- Irie: section completion times and cumulative stuck-recovery counts in the ICRA 2024 QRC, plus an escape-strategy comparison. — [manuscript](https://www.furo.org/irie/papers/ar_qrc2024.pdf)
- ATRos and FLORES give only qualitative 13 and 15 cm stair demos. ATRos reports no push tests, although perturbations are randomised in training. — [ATRos](https://arxiv.org/html/2510.09980v1), [FLORES](https://arxiv.org/html/2507.22345v1)
- MoE-Loco: stair sets at 5-15 cm, up and down, in quadrupedal and bipedal modes. — [arXiv HTML](https://arxiv.org/html/2503.08564v1)

### Inferences
- A protocol matching the DHAV-Hy goals combines several of these:
  - CTBC/Chamorro-style success-rate tables at 6/8/10/12/14 cm steps and curbs, approached at several speeds and yaw angles.
  - A fall definition of roll or pitch above 70°.
  - Push tests at 250 N with and without the 10 kg payload.
  - Irie-style counts of stalls longer than 2 s.

### Gaps
- No 2025+ wheeled-legged paper found reports push-recovery success together with step climbing.
