# Fastest gaits on legged robots: timing, specification, control, limits (researcher notes, 4 Dec 2026)

Method: PDFs fetched (arXiv / author pages) and converted to text locally (pymupdf), then read section by section;
numbers quoted with their location in the source. "Read" status is given per source. Inferences for DHAV-Hy are
marked **(inference)**. Sources already read by the team (00_robot_context.md) are only cited, not re-summarised.

Layout: A = one record per source (what was read, numbers with location); A19 = sources that could not be opened;
B = summary table; Q1-Q5 = the key questions (findings / inferences / gaps); last = overall inference for DHAV-Hy.

Local copies: PDFs in `D:\inter iit\collab\obj5\gait_lit\pdfs`, text in `...\gait_lit\txt` (page markers `=== PAGE n ===`).

## A. Per-robot / per-paper records

### A1. Yang, Zhang, Coumans, Tan, Boots 2021 (CoRL), "Fast and efficient locomotion via learned gait transitions", Unitree A1 (15 kg)
Read: full text arXiv 2104.04644 v3 (main body pp. 1-9 + appendix pp. 12-17 scanned for method). [arXiv 2104.04644](https://arxiv.org/pdf/2104.04644)
- Controller: HYBRID. High-level gait policy (MLP, 1 hidden layer 256 tanh, trained by CMA-ES) at 20 Hz outputs
  a = [f, p_swing, theta2, theta3, theta4]; low-level centroidal convex MPC (stance) + PD swing at 500 Hz (Sec 3, 4.2, 5.1, p.3-5).
- Gait specification: explicit per-leg phase clock. Each leg starts a cycle in swing (phi_i = 0), switches to stance at
  phi_swing = 2 pi p_swing; f in (0, 4 Hz]; p_swing in (0, 1); phase offsets theta_i relative to FR (Sec 3.2, p.3-4).
- Reward (Eq. 3, p.5): r = c - w_v ((v_des - v)/v_des)^2 - w_e * sum_i max(tau_i w_i + alpha tau_i^2, 0) / (m g v_des),
  alpha = 0.3, m = 15 kg, c = 3, w_v = 1, w_e = 0.37. Command ramps 0 -> 2.5 m/s at 1 m/s^2. Early termination on fall.
- Hand-tuned reference gaits (Table 1, p.6; leg order FR, FL, RR, RL): Walk 2 Hz, swing 0.3, phases [0, pi, 1.5pi, 0.5pi];
  Slow trot 2 Hz, 0.5, [0, pi, pi, 0]; Rapid trot 4 Hz, 0.5; Fly trot 4 Hz, swing ratio 0.6 (duty 0.4), [0, pi, pi, 0].
- Learned transitions (Sec 5.2, p.6-7): walk < 0.9 m/s, trot 0.9-1.8 m/s, fly-trot >= 1.8 m/s "with noticeable airborne
  phases ... (characterized by p_swing > 0.5)"; f and p_swing both rise with speed (Fig. 3: f up to ~4 Hz, swing ratio up
  to ~0.6). CoT: walk best < 0.8 m/s, trots 0.8-2 m/s, fly-trot best > 2 m/s (Fig. 4).
- Gallop vs fly-trot: a gallop obtained by limiting phase-offset ranges was "30% less efficient than the flying trot on
  our robot, in contrast to animals" (Sec 5.2, p.7); they cite Hyun 2016 [39] for the same robot/animal difference.
- Top speed: 2.5 m/s real (5 body lengths/s), which is also the training command ceiling (Sec 5.3, p.7). Speed was not
  pushed; no limit analysis. Froude not reported. No trunk pitch amplitude reported.

### A2. Fu, Kumar, Malik, Pathak 2021 (CoRL), "Minimizing energy consumption leads to the emergence of gaits", A1
Read: full text arXiv 2111.01674 (main + supplementary A-E). [arXiv 2111.01674](https://arxiv.org/pdf/2111.01674)
- Controller: pure end-to-end RL (RMA base policy + adaptation module), policy 100 Hz (supp. A, p.11), RaiSim.
- Gait specification: none (no clock, no gait reward). Reward (Eq. 3-5, p.4): r = -alpha2 |vx - v_target| - |vy|^2
  - |w_yaw|^2 + alpha1 (-tau^T qdot) + c, with c = 20 v_target, alpha1 = 0.04, alpha2 = 20. Fractal terrain was needed:
  on flat ground "All training trials converge to unnatural and unstable gaits" (Sec 4.4, p.7-8; supp. C).
- Emergent gaits, one policy per speed (Sec 4.1, p.6): walk at 0.375, trot at 0.9, "bouncing with approximately half the
  gait cycle as flight phase" at 1.5 m/s target (real 1.714 m/s avg, 3 trials). Supp. B.1 (p.12): at high speed "the robot
  gallops for the first few seconds, where the front two legs leave the ground first ... Then, it switches to using
  bouncing gait where the four legs hit the ground at approximately the same time" (i.e. a pronk-like bounce).
- Froude (F = v^2/(g h), h = hip height; Table 3, p.6): walk 0.059, trot 0.316, bounce 1.110 (A1, real).
- Gait transition: naive multi-speed training "collapse[d] to only two modes: walking and trotting, but trotting at high
  speeds is not energy-efficient" (Sec 4.3, p.7). Fix = distil the three fixed-speed experts into one velocity-conditioned
  policy, L2 imitation linearly annealed to zero during the first 2500 iterations, then RL only (Sec 4.3; supp. E, p.13).
- MPC baseline gait table (supp. D, p.13; convex MPC reference implementation for A1): trot duty 0.6, initial phases
  [0.9, 0, 0, 0.9], stance duration -0.15 v + 0.325 s, tested 0.5-1.5 m/s; bounce duty 0.35, phases [0,0,0,0] (all legs
  together), stance 0.04 s, tested 1.0-2.0 m/s.
- Speed limit: not studied (max 1.7 m/s). No pitch numbers.
- **(inference)** Relevant mechanism: a fast gait that is not wanted at low speed was obtained by per-speed experts +
  distillation, not by one multi-speed reward. This matches the team's teacher->student practice.

### A3. Shafiee, Bellegarda, Ijspeert 2023/2024, "DeepTransition / Viability leads to the emergence of gait transitions", A1
Read: arXiv 2306.07419 v2 main text pp. 1-11 and Methods pp. 12-16 (searched supplementary pp. 22-30). Nature Comms version
not opened. [arXiv 2306.07419](https://arxiv.org/pdf/2306.07419)
- Speeds are low: walk / trot policies trained at 0.3-1.0 and 0.9-2.1 m/s (Methods, p.15); trot-pronk transition on gaps at
  1.3 m/s real, up to 1.5 m/s in sim (p.5, p.9). Not a top-speed paper.
- Gait specification: CPG oscillators (amplitude mu, frequency omega per leg) whose phase coupling matrix fixes walk / trot;
  the frequency upper bound is a linear function of commanded speed, omega_max from 23 -> 60 rad/s (walk) and
  30 -> 70 rad/s (trot) across the speed range (Eq. 5, p.15). Policy at 100 Hz, oscillators integrated at 1 kHz (supp. p.24).
- Finding relevant to gait change: walk->trot reduced CoT and the CV of stride duration (periodicity) and the lateral DCM
  offset and body angular velocity (Fig. 2, p.4-5). Trot->pronk on gaps was NOT explained by CoT or peak force (peak forces
  rose after the transition, p.6); success rates with forced walk / trot / bound coupling were 48 / 13 / 25 % (p.8).
- Horses' extended-gait data and the robot both show "increase their velocity by lengthening their stride while maintaining a
  relatively constant frequency" (p.5) and a sharply rising CoT for a gait pushed outside its trained speed range (Fig. 2C).

### A4. Bellegarda, Chen, Liu, Nguyen 2022 (IROS), "Robust high-speed running for quadruped robots via deep RL", A1 (~12 kg)
Read: full text arXiv 2103.06484 (7 pages). [arXiv 2103.06484](https://arxiv.org/pdf/2103.06484)
- Controller: pure RL (PPO, LSTM policy) outputs Cartesian foot positions at 100 Hz, x in [-0.2, 0.2], y in [-0.05, 0.05],
  z in [-0.33, -0.15] m, tracked by Cartesian PD tau = J^T [Kp (p_d - p) - Kd v], Kp = 500 I, Kd = 10 I, at 1 kHz, plus joint
  damping 5 (Sec III-A, p.3).
- Gait specification: no clock. Reward Table I (p.3): velocity 1 - |v - v_des| (w 0.1); "feet swing reward"
  sum_i (t_i^k - t_i^(k-1) - 0.5) (w 0.2; t_i^k = time of k-th touchdown of foot i, i.e. rewards touchdown intervals
  above 0.5 s); energy integral |tau . qdot| dt (w -0.008); orientation (w -0.1); lateral drift |y| (w -0.1);
  height |z - 0.3| (w -0.1). "a simple reward ... only of velocity tracking and a penalty on energy is sufficient for
  learning fast and natural gaits" in sim (p.3). Command sampled 0.7-4 m/s per episode.
- Emergent gait: bounding (hardware, Fig. 4 / Sec IV-5), "galloping and bounding" (Conclusion). No frequency, duty or flight
  numbers given in the text.
- Speed: 4 m/s in PyBullet / Gazebo (sim-to-sim) without load, 3.5 m/s with 10 kg; hardware 2 m/s (with 5 kg load)
  (abstract, Fig. 3, p.6). Pitch: Fig. 7 only (axis -0.4 to 0.2 rad, "the pitch remains similar" with loads); no number in text.
- What limited speed (Sec IV-5, p.6): sim-to-real gap; "the motors are not being modeled (i.e. no delay or battery depletion)
  ... commanded torque cannot be achieved on the hardware"; motor dynamics at the max torque-speed boundary not captured;
  contact / deformable feet; noisy state estimation.
- Joint-space actions with PD (various kp/kd) were fast in PyBullet but transferred badly to Gazebo (Table V, p.6).

### A5. Bellegarda & Ijspeert 2022 (RA-L), "CPG-RL", A1 - low speed, cited only for the interface
Read: arXiv 2211.00458 text searched for timing / limits; method p.3-5 read. [arXiv 2211.00458](https://arxiv.org/pdf/2211.00458)
- Policy (100 Hz) outputs per-leg CPG amplitude mu in [1, 2], frequency omega in [0, 4.5] Hz and psi in [-1.5, 1.5] Hz;
  oscillators + foot-trajectory map + joint PD at 1 kHz (p.3, lines "The agent selects these parameters at 100 Hz").
  Tested speeds 0.2-1 m/s (Table II, p.6-7); not a speed paper.

### A6. Bellegarda, Shafiee, Ijspeert 2024, "AllGaits: learning all quadruped gaits and transitions", Go1 (sim + hardware)
Read: full text arXiv 2411.04787 (7 pages). [arXiv 2411.04787](https://arxiv.org/pdf/2411.04787)
- Controller: RL policy (100 Hz) sets CPG mu in [1, 2], omega in [0, 8] Hz per leg; a USER-SUPPLIED coupling matrix fixes the
  gait (strong coupling); pattern formation maps CPG state to foot positions (style params body height h in [0.18, 0.35],
  foot offset x_off in [-0.08, 0.03], clearance g_c in [0.02, 0.12], penetration g_p in [0, 0.015] m), IK, joint PD 1 kHz
  (Fig. 2, Sec II-A/B, p.3). Reward Table I (p.3): exp velocity tracking (3 dt), -||v_yz||^2 (2 dt), -||w||^2 (0.1 dt),
  power -|tau . qdot| (0.001 dt). Command 0.2-3 m/s; Kp 30-100, Kd 0.5-2 randomised (Table II, p.4).
- Gait table (Fig. 3, p.3; foot touchdown time as fraction of cycle, columns FR, FL, HR, HL; transcribed from the figure's
  text layer - verify visually): L-S walk 0 / 0.5 / 0.75 / 0.25; amble 0 / 0.5 / 0.8 / 0.3; trot 0 / 0.5 / 0.5 / 0; pace
  0 / 0.5 / 0 / 0.5; bound 0 / 0 / 0.5 / 0.5; pronk 0 / 0 / 0 / 0; canter 0 / 0.7 / 0.3 / 0; transverse gallop
  0.6 / 0.5 / 0.1 / 0; rotary gallop 0.5 / 0.6 / 0.1 / 0.
- Results in sim (Sec III-A, p.4-5; Fig. 5): best CoT: walk 0.3-0.9 m/s, then **pace lowest CoT 0.9-3.0 m/s**, amble second;
  all optimal styles use the lowest clearance 0.02 m. Mean body angular velocity: trot lowest at low speed, **bound lower at
  higher speeds**, **pronk best at the highest speeds** ("locomotes with a flat base") (Sec III-C, p.6). Pronk had "notable
  difficulty" with x_off = +0.025 above 2 m/s (Fig. 4 caption, p.5).
- Gait switching: any gait to any gait "at any velocity, just by re-sampling the coupling matrix, without any explicit input
  to the policy network" (Sec III-D, p.6, hardware video). Top speed in this paper: 3 m/s commanded in sim; no hardware speed
  numbers; no flight / pitch numbers.
- **(inference)** The pace result matters for DHAV-Hy: in a pace the same-side front and hind legs move together, which is
  exactly the configuration that does not close the same-side wheel gap (own_measurements sec 3 (b)). AllGaits shows a pace is
  a learnable, efficient gait on a small quadruped up to 3 m/s; it says nothing about speeds above 3 m/s or lateral sway.

### A7. Kim, Lee, Park 2024 (KAIST), "A learning framework for diverse legged robot locomotion using barrier-based style rewards", HOUND (45 kg)
Read: full text arXiv 2409.15780 (7 pages; Sec III-B gait encoding, III-C, IV gallop experiment). [arXiv 2409.15780](https://arxiv.org/pdf/2409.15780)
(Not the same paper as the team's hound.md = arXiv 2312.17507, which reached 6.5 m/s with a contact-pattern trot reward.)
- Controller: pure RL, 100 Hz deployment; style enforced by relaxed log-barrier rewards (Sec III-A, III-C).
- Gait specification = clock-driven contact constraint (Sec III-B, p.3): g_i(t) = sin(2 pi (t/T + phi_i));
  f_i = g_i if foot i in contact, -g_i otherwise; constraint f_i >= d_lower. d_lower = 0 forces stance in the first half
  period and swing in the second; d_lower = -0.6 lets stance / swing vary 30-70 % of T without big penalty. For galloping
  d_lower = -0.3 ("stricter"), joint velocity bounds +-16 rad/s, pitch-rate bounds widened above 3.0 m/s command (p.4).
  Swing-foot clearance constraint tied to the same clock, p_des = 0.15 m (Eq. 3).
- Gait tables (p.3; legs ordered RH, LH, RF, LF): trot T = 0.72 s, "diagonal leg pairs phi_1,3 = 0 and phi_2,4 = 0.5"
  (note: with the paper's own ordering, legs 1 and 3 are RH and RF, i.e. the same side - the text is internally
  inconsistent; either the ordering or the indices are misprinted);
  transverse gallop (high steps) T = 0.82 s, phi = [0, 0.2, 0.5, 0.7]; **rotary gallop (fast running) T = 0.72 s,
  phi = [0, 0.2, 0.7, 0.5]**. Above 1.75 m/s command: stance T_st = L / v_cmd with L = 0.63 m, swing T_sw fixed 0.36 s,
  phase offsets [0, 0.4 T_st/T, 0.5 + 0.4 T_st/T, 0.5] (heuristic from Park et al. Cheetah 2 bounding [30]).
- Result (Sec IV, p.6, Fig. 6a): treadmill gallop 4.67 m/s; measured stance 0.40 s at 1.26 m/s and **0.11 s at 4.67 m/s**;
  pitch plotted in Fig. 6a (no amplitude number in text).
- **(inference, arithmetic on the paper's rule)** At 4.67 m/s the rule gives T_st = 0.63/4.67 = 0.135 s and
  T = 0.135 + 0.36 = 0.495 s (~2.0 Hz), duty ~0.27 per leg. Note this gallop (4.67) is SLOWER than the same lab's
  trot-like contact-reward policy on the same robot (6.5 m/s, hound.md): on HOUND the gallop did not raise top speed.

### A8. S-Cheetah (arXiv 2605.27909, 2026), 20 kg quadruped with 3-DOF active spine - SIMULATION ONLY
Read: full text (9 pages): design Sec II, method Sec III (curriculum, gait reward), results Sec IV-A. [arXiv 2605.27909](https://arxiv.org/pdf/2605.27909)
- Robot: 20 kg, body length 625 mm, leg length 580 mm (p.2). Policy 50 Hz -> 15 joint targets -> PD (p.3).
- Gait specification: reward only, no clock. Gait reward (Eq. 2, p.4): for each ipsilateral pair (front pair, rear pair)
  the touchdown phase offset delta is compared with a target delta*; r_pair = exp(-Delta_delta^2 / sigma^2),
  r_gait = r_front * r_rear. "we impose no explicit constraint on the phase relationship between the front and rear limb
  groups, nor on the duration of aerial phases"; delta* != 0 "to prevent bounding (delta* = 0)". Numerical delta*, sigma not
  given in the text. Plus air-time and velocity rewards; velocity-range curriculum (start 10 %, +0.1 when tracking reward > 80 %)
  and acceleration-limited command ramp (Eq. 1).
- Emergent gait: rotary G2 gallop with two aerial phases, footfall LH -> RH -> RF -> LF (p.4).
- Speed (Sec IV-A, p.5, Fig. 6): spine 6.9 m/s (Isaac Sim) / 6.0 (MuJoCo); **rigid trunk 6.0 (Isaac) / 4.8 (MuJoCo)**. Spine pitch
  range [-0.5, 0.25] rad (Isaac), [-0.6, 0.3] rad (MuJoCo). No stride frequency, duty or flight % numbers in the text.
- **(inference)** Froude with leg 0.58 m: rigid 6.0 m/s -> Fr = 36/(9.81*0.58) = 6.3. A rigid-trunk gallop on a
  20 kg robot was not faster than DHAV-Hy's current trot (6.24 mean) in sim, and needed a 0.58 m leg.

### A9. Cheng, Alqaham, Gan 2024, "Harnessing natural oscillations for high-speed, efficient asymmetrical locomotion", A1 bound
Read: full text arXiv 2405.17579 (6 pages). Code link github.com/DLARlab/HarnessingNaturalOscillationsRobot (not opened).
[arXiv 2405.17579](https://arxiv.org/pdf/2405.17579)
- Controller: MODEL-BASED. Single-rigid-body trajectory generation + QP for GRFs + joint control; bound with two flight
  phases (state machine Fig. 1B). Three hip-reference models compared (Sec II-B, III-A):
  (a) "CoM driving" (no body rotation, hip moves straight at constant height, as in Mini Cheetah / A1 MPC): stable bound
      but **could not exceed 0.3 m/s**; QP fights pitch at every touchdown -> large vertical impulses; robot "accelerated
      during front stance and decelerated during rear stance".
  (b) LIP hip model (torso free to pitch): tracks to 3.0 m/s, then loses contact and falls; pitch ~0.15 rad average.
  (c) SLIP hip model, hip height z_H = -(0.01 + 0.0025 v) sin(pi t_s / (T gamma)) + (0.3 - 0.01 v) (Eq. 3; T stride
      duration, gamma duty factor): reaches **nearly 4 m/s** in Gazebo (3.6 m/s at the GRF snapshot), pitch oscillation
      **up to 0.3 rad**, mean pitch -0.16 rad (rear hips sag), lower and smoother vertical GRFs (Sec III-A-3, Fig. 4-5).
- What limited speed (p.4): at ~4 m/s "mechanical interferences arose as the legs converged beneath the torso during aerial
  phases"; they narrowed the front feet's lateral spacing and widened the rear (cheetah-like) to fix it, but tracking then
  degraded. Hardware (tethered): 0.6 m/s LIP, 2.0 m/s SLIP (p.6). No stride frequency / duty numbers given.
- **(inference)** Two direct lessons for a DHAV-Hy bound: (1) a level-trunk bound controller self-limits (the same thing our
  planar rig saw: front stance alone pitches the trunk); allowing ~0.15-0.3 rad pitch was what unlocked speed; (2) front and
  hind legs collide under the body at speed unless the front track is narrower than the hind track - the same "let the
  wheels pass side by side" fix as own_measurements 3(a).

### A10. "Duty factor predicts robust constrained quadrupedal locomotion across gait types" (arXiv 2609.22073, CMU, 2026)
Read: text searched; Sec III-V read in part. [arXiv 2609.22073](https://arxiv.org/pdf/2609.22073)
- Low-speed robustness study (Spirit 40 model, Go2 hardware; speeds 0.25-2.5 m/s, narrow-beam crossing at 0.3 m/s). Finding:
  at matched duty factor, gait type explains little; higher duty factor -> stronger error contraction (Sec V, Table III).
  Minimum duty 0.5 for trot = "lowest values that avoid a full aerial" phase (p.5). Not a top-speed source.

### A11. Peng et al. 2020 (RSS), "Learning agile robotic locomotion skills by imitating animals", Laikago
Read: arXiv 2004.00784 Sec IV-VI and appendix tables searched (14 pages). [arXiv 2004.00784](https://arxiv.org/pdf/2004.00784)
- Controller: RL imitation of retargeted dog mocap; policy 30 Hz -> PD targets; imitation reward weights w_p 0.5, w_v 0.05,
  w_e 0.2, w_rp 0.15, w_rv 0.1 (Sec IV, p.4). Gait = whatever the reference clip contains (pace, trot).
- Speeds are low: manufacturer gait ~0.84 m/s, Dog Trot policy 1.08 m/s, backwards trot 1.20 m/s (Sec VI-B, p.7).
  Pacing is described as a slow-speed gait (p.6). Only relevant as the reference-motion specification method.

### A12. Ji, Lee, Bang, Hwangbo et al. 2022 (RA-L), "Concurrent training of a control policy and a state estimator", Mini Cheetah
Read: arXiv 2202.05481 Sec II-IV (reward Table II, curriculum, high-speed experiment). [arXiv 2202.05481](https://arxiv.org/pdf/2202.05481)
- Controller: pure RL, policy + estimator at 100 Hz, PD to torque (p.3-5). No clock, no gait table.
- Gait specification: only an air-time reward (Table II, p.4): in stance command clip(T_s - T_a, -0.3, 0.3); otherwise if
  T_max < 0.25 s: min(max(T_s, T_a), 0.2) (T_s, T_a = current stance / air durations). The built-in contact estimator
  could not be used because "our learned policy inherently changes gait patterns over speeds" (p.6). Gait at top speed
  is not characterised (no frequency / duty / flight numbers).
- Speed: forward command curriculum V_max = 1 + 2.5 / (1 + exp(-0.002 (t - 1000))) up to 3.5 m/s (Eq. 1); hardware
  **3.75 m/s** outdoors on normal ground, 3.54 m/s on mu = 0.22 (Sec IV-3, p.7). Built-in MPC could not exceed 1.7 m/s.
  Limit analysis: none beyond "tested ... repeatedly until the robot fell".

### A13. Tencent "Lifelike agility and play" (Han et al. 2024, NMI), MAX robot (14 kg) - not a speed source
Read: arXiv 2308.15143 searched for speed / gait / control rate (36 pages). [arXiv 2308.15143](https://arxiv.org/pdf/2308.15143)
- Primitive controller queried at 50 Hz, PD at 500 Hz (p.~20, line "The PMC is queried at 50Hz"); training speed commands
  0.5-3.0 m/s; animal-data mean speed ~0.8 m/s. No gallop / bound timing or top-speed result. Skip for speed.

### A14. MIT Cheetah-Software convex-MPC gait table (Mini Cheetah / Cheetah 3 open-source code) - CODE READ
Read: `ConvexMPCLocomotion.cpp` (lines 18-45, 111-150), `Gait.cpp` (full), `FSM_State_Locomotion.cpp` (lines 20-37) from
github.com/mit-biomimetics/Cheetah-Software (master). Di Carlo et al. 2018 IROS paper PDF could NOT be opened (MIT DSpace
returned a 1.5 kB non-PDF page twice); Katz 2019 ICRA PDF not opened (IEEE only). So the gait timing below is from the
code, not from the papers. [ConvexMPCLocomotion.cpp](https://github.com/mit-biomimetics/Cheetah-Software/blob/master/user/MIT_Controller/Controllers/convexMPC/ConvexMPCLocomotion.cpp),
[Gait.cpp](https://github.com/mit-biomimetics/Cheetah-Software/blob/master/user/MIT_Controller/Controllers/convexMPC/Gait.cpp)
- Gait = `OffsetDurationGait(nSegment=10, offsets, durations)`: cycle split into 10 MPC segments; leg j is in stance while
  (segment - offset_j) mod 10 < duration_j (Gait.cpp:118-142). Segment length dtMPC = dt * iterationsBetweenMPC with
  iterationsBetweenMPC = 27 / (1000 dt) for Mini Cheetah and 33 / (1000 dt) for Cheetah 3 (FSM_State_Locomotion.cpp:24-33)
  -> nominal segment 27 ms / 33 ms -> **cycle ~0.27 s (~3.7 Hz) Mini Cheetah, ~0.33 s (~3 Hz) Cheetah 3** (integer
  truncation of iterations can shorten it slightly; dt not checked). Cycle time is FIXED; speed changes only step length.
- Table (ConvexMPCLocomotion.cpp:23-38; leg order FR, FL, HR, HL - consistent with trot pairing legs 0 & 3):
  trotting offsets (0,5,5,0), durations 5 (duty 0.5, no flight); **trotRunning (0,5,5,0), durations 4 (duty 0.4 ->
  two flights of 0.1 cycle = 20 % airborne)**; **bounding (5,5,0,0), durations 4** (front pair half a cycle after hind,
  duty 0.4, two 0.1-cycle flights); pronking (0,0,0,0) dur 4; **galloping (0,2,7,9) dur 4** (commented alternatives
  dur 6 and dur 3); pacing (5,0,5,0) dur 5; walking (0,3,5,8) dur 5; "Flying nine thirteenths trot" = MixedFrequencyGait
  periods (9,13,13,9) segments, duty 0.4; "Double trot" periods (8,16,16,8), duty 0.5.
- The run-time gait switch (lines 133-149) selects 0 trot, 1 bound, 2 pronk, 3 "nine-thirteenths", 4 stand, 5 trotRunning,
  6/7 double trot, 8 pace. **The `galloping` object is constructed but is not reachable from the switch** in this version.
- Horizon = one gait cycle (horizonLength 10). MPC mu = 0.4, f_max = 120 N (setup_problem(dtMPC, horizon, 0.4, 120), line 44).
- **(inference)** MIT's model-based fast gaits are all fixed-period ~3.7 Hz, duty 0.4 patterns with 20 % flight; bound and
  gallop use the same duty and frequency as the flying trot, differing only in offsets.

### A15. IRRL code (Jin et al. 2022 NMI, BlackPanther) - CODE READ (the team's notes say the repo was not read yet)
Read: `IRRL/FlexibleRobotRaisimGym/.../BlackPanther_V55/Environment.hpp` (gait switch lines 395-409, observation 956-973,
reference generator 1768-1842, reward 1440-1530, defaults 1929-2054), `urdf/default_cfg.yaml` (full), `script/config/bp5_test.yaml`
(full), `script/utils/GaitGenerator.py` (searched). Paper (Nature MI 4:1198) NOT opened by me; the team's
Gait_Optimization_Papers.md sec 1.8 already holds the reward and relaxation schedule. [repo](https://github.com/WoodenJin/High_Speed_Quadrupedal_Locomotion_by_IRRL)
- Reference motion = analytic kinematic gait generator (NOT mocap): per-leg phase real_phase = ((t + phase_i * period) mod
  period) / period; stance while real_phase < lam; stance foot moves on a cubic Bezier from +step/2 to -step/2 with
  step = v_cmd * lam * period (so the foot moves backward at the commanded speed), swing on a Bezier with apex
  up_height; then IK -> reference joint angles (Environment.hpp:1772-1841).
- Gait phases (Environment.hpp:398-409, leg order FR, FL, HR, HL): trot [0.5, 0, 0, 0.5]; **bound [0.5, 0.5, 0, 0]**;
  gallop [0, 0.25, 0.5, 0.75] (alternative commented [0.667, 0.333, 0.333, 0]). Code default period 0.5 s, lam 0.65
  (lines 1940-1941), but **both shipped configs use period 0.2 s (5 Hz) and lam 0.5 (duty 0.5)**, swing apex 0.08 m,
  stand height 0.28-0.30 m, PD stiffness 40 / damping 1, control_dt 0.002 s, sim dt 0.00025 s, Vx max 5.0 m/s.
  default_cfg.yaml uses **GaitType 1 (bound)** with `WILDCAT: True` ("mimic boston dynamics wild cat way" - it mirrors the
  step direction, line 1773); bp5_test.yaml uses GaitType 0 (trot).
- The policy observes a clock sin / cos(2 pi t / period) when the analytic generator is used (lines 964-967).
- Reward coefficients in default_cfg.yaml: BodyPos 0.05, BodyAttitude 0.05, Joint (imitation) 0.1, Vel 0.6, Torque 0.3,
  Contact 0, EndEffector 0, terminal -1 (= tracking-dominated "relaxed" weights); bp5_test.yaml: Joint 0.4, Vel 0.2,
  BodyPos 0.2, Attitude 0.2, Torque 0.1, Contact 0.1. Reward forms DeepMimic-style exp kernels (Environment.hpp:1444-1529).
- **(inference)** The published 5 m/s-class BlackPanther training used a 5 Hz, duty-0.5 reference with a clock input; a
  bound reference was a first-class option in the code. The team's BP2 notes report the later robot's fastest gait; this
  repo shows the reference generator they started from.

### A16. Scout II (McGill; Talebi, Poulakakis, Smith, Papadopoulos, Buehler 2000-2006) - open-loop bound, half-bound, rotary gallop
Read: (1) Poulakakis & Smith, ICRA 2004 "Experimentally validated bounding models for the Scout II" (full text, OCR'd scan;
tables partly garbled), [PDF](https://bpb-us-w2.wpmucdn.com/sites.udel.edu/dist/2/1060/files/2022/10/C06-Experimentally-Validated-Bounding-Models-for-the-Scout-II-Quadruped-Robot.pdf);
(2) Poulakakis, Smith, Buehler, "On the dynamics of bounding and extensions: towards the half-bound and gallop gaits"
(full text, 10 pp.), [PDF](https://bpb-us-w2.wpmucdn.com/sites.udel.edu/dist/2/1060/files/2022/10/BC02-On-the-Dynamics-of-Bounding-and-Extensions-Towards-the-Half-Bound.pdf);
(3) Poulakakis, Papadopoulos, Buehler IJRR 2006 "On the stability of the passive dynamics of quadrupedal running with a bounding
gait" (searched; Sec 5-7 read), [PDF](https://nereus.mech.ntua.gr/pdf_ps/IJRR06.pdf). Talebi 2000 ISER and IJRR 2005 not opened.
- Robot: one actuator per leg (hip), compliant prismatic legs, no leg-length control in flight (ICRA04 Sec II).
- Controller: MODEL-FREE, essentially open loop. Per-leg-pair state machine with 3 states, events touchdown / sweep limit /
  lift-off (ICRA04 Fig. 3-4): FLIGHT = servo leg to a fixed touchdown angle relative to the body; STANCE-RETRACTION = sweep
  leg back with torque at the motor torque-speed line tau = -(tau_0 + lambda * omega) at 36 V (actuators "typically operate
  at their limits"); STANCE-BRAKE = PD hold at the sweep-limit angle (needed for toe clearance; it brakes the robot).
  Parameters (Table I): touchdown angle front 21 deg / back 19 deg; sweep limit 0 / 0 deg; flight PD (250, 5); brake PD (300, 5).
- Gait specification: no clock, no timing. The gait EMERGES from touchdown angles + pitch dynamics. Speed ~1.3 m/s on carpet
  (ICRA04 Sec II-B; IJRR06 p.2). Stride frequency / duty / pitch were measured over 70 strides (ICRA04 Sec IV, Fig. 12) but the
  OCR of that table is unreadable - numbers not extracted.
- Half-bound and rotary gallop (BC02 Sec 6): same controller plus asymmetric states for a lateral pair; the phase lag is
  produced by DIFFERENT TOUCHDOWN ANGLES in the pair: front leg 1 at 17 deg, leg 3 at 32 deg -> half-bound (hind legs stay in
  phase); rotary gallop adds hind legs 4 at 17 deg, 2 at 32 deg (a 15-deg difference between hind legs in double flight).
  Half-bound settled ~1 s after start. Claimed first robot implementation of half-bound and rotary gallop.
- Passive stability (IJRR06 Sec 5-6; BC02 Sec 5): conservative sagittal model; bounding fixed points exist passively;
  the largest return-map eigenvalue enters the unit circle only "for sufficiently high forward speeds and pitch rates"
  (BC02 Fig. 6 right: 1.5 vs 4 m/s, apex 0.35 m). At higher speed the double-stance bound region shrinks (IJRR06 p.~1250).
  Real Scout II runs are stable at "approximately 1/3 the speeds predicted"; blamed on the stance-brake phase, actuator
  saturation ("motor saturation comes almost immediately after touchdown, resulting in very small torques throughout the
  stance-retraction phase"), damping, slip, impact losses (IJRR06 Sec 6).
- **(inference)** Scout II shows a bound / half-bound can be held with NO timing reference, by touchdown-angle rules alone, and
  that pitch oscillation is part of the stable cycle, not a disturbance. The half-bound was produced by a fixed angle
  difference between the two front legs - a "rule" of exactly the kind the team writes into teachers.

### A17. Yu, Acero, ... (Oxford / UCL) 2025, "Discovery of skill switching criteria for learning agile quadruped locomotion", A1
Read: arXiv 2502.06676 Sec 2 (rewards, Tables 1-2), Sec 4 (results, ablation), Sec 5; speed plots are figures only.
[arXiv 2502.06676](https://arxiv.org/pdf/2502.06676)
- Single-skill experts (trot, bound, gallop, fall recovery) trained separately; then a gating network blends them
  (multiplicative composition), all at 25 Hz, PD at 1 kHz (p.7). Each expert observes a phase clock (sin 2 pi phi, cos 2 pi phi)
  (p.4). Gait = reference foot-contact reward, weight w_f = 0.476 of the total (Table 2, "Gaits" row; other weights 0.017-0.170).
  Trot / bound trained at a fixed desired velocity; gallop "by maximizing velocity" (reward v_x^2) (p.4-5).
- Switch criteria: contact reference chosen by goal distance (trot if |d| < x1, bound if x1 <= |d| < x2, gallop otherwise),
  x1, x2 found by Bayesian-style optimisation (27 iterations) (p.7-9).
- Results: trot -> bound -> gallop with increasing estimated speed on hardware (Fig. 7a; **no speed numbers in the text**).
  Roll / pitch amplitude grows from trot to bound to gallop (p.10). Manual discrete switch bound -> gallop FAILED on hardware
  (sometimes tripping the Unitree power protection); a discrete trot -> bound switch "at an improper gait phase" put the rear
  knees near the ground or lifted the front legs high (p.11). Gallop not 100 % reliable in the real world (p.14).
- **(inference)** Gait switching at speed is risky when done as a discrete policy swap; blending experts (or a single
  distilled student) gave continuous transitions. Relevant to "switch gear 3 on only above the current gait's speed".

### A18. Alqaham, Cheng, Gan 2025, "16 ways to gallop: energetics and body dynamics of high-speed quadrupedal gaits", A1 model
Read: full text arXiv 2503.13716 (7 pages). Code github.com/DLARlab/16WaystoGallop (not opened). [arXiv 2503.13716](https://arxiv.org/pdf/2503.13716)
**The one source found that treats LOW-FLIGHT gallops explicitly.**
- Method: full 3D A1 floating-base model (r_b, theta_b, 12 leg joints), trajectory optimisation (FROST + Ipopt) per gait and
  speed, minimising work-based CoT = int |u . qdot| dt / (m g dx); constraints include joint, joint-velocity, torque limits,
  friction cone, periodicity, touchdown foot velocity (Sec II-C, p.4). Speeds 0.5-6.6 m/s in 0.1 steps.
- Gait classes (Sec II-A, p.2-3) from duty d_t, fore-lag d_f, hind-lag d_h, fore-hind mid-stance lag d_p:
  **G0 = no flight phase** (1 - d_t < d_p < d_t); GG = one gathered flight; GE = one extended flight; G2 = two flights
  (d_t < d_p < 1 - d_t). Transverse if d_f, d_h same sign, rotary if opposite.
- Feasible speed range (Sec III-A, p.5): **G0 0.5-5.5 m/s**, GG and GE 0.6-5.8 m/s, **G2 0.5-6.6 m/s**. What limited speed:
  "high-speed motion is restricted by hip and knee torque saturation" (p.4).
- CoT: below 1.5 m/s G0 best (0.18 vs G2 0.5 at 0.5 m/s); 2-3 m/s all ~0.2; above 3 m/s G0 / GE rise steeply; at 5.5 m/s
  G2 ~0.5 vs G0 1.6 and GG / GE ~1 (p.5). Rotary vs transverse: "nearly identical energy trends".
- Trunk motion at 5 m/s (Sec III-B, p.5-6): **pitch range G0 10 deg, GE 12 deg (-6 to 6), GG 14 deg (-8 to 6), G2 ~20 deg
  (-15 to 5)** rotary (16 deg transverse). Roll range G2 4-5.5 deg, GG up to 10 deg, GE 11 deg, G0 8-10 deg. Yaw < ~5 deg.
- Gazebo QP-controller check of G2 (Sec III-C): footfalls reproduced, CoT higher than optimised; pitch range ~7 deg in sim vs
  12 deg optimised at ~1 m/s.
- **(inference)** On a 12 kg robot, a NO-flight gallop (G0) was dynamically feasible up to 5.5 m/s with only ~10 deg pitch range,
  but it costs ~3x the energy of the two-flight gallop at 5.5 m/s and tops out 1.1 m/s lower. Flight buys speed and energy;
  going to zero flight is possible but caps speed earlier under the same torque limits. For DHAV-Hy the energy cost is
  not scored, the torque-limit time is.

### A19. Sources I could NOT open (no conclusions drawn from them)
- Hyun, Seok, Lee, Kim 2014 IJRR "High speed trot-running" (MIT Cheetah 1): Semantic Scholar lists a green OA copy at
  hdl.handle.net/1721.1/98270, but MIT DSpace served a 1.5 kB bot-check page to every request (and HTTP 429 to WebFetch);
  I did not try to get around it. Only the abstract-level claim is known: "up to 6 m/s (Froude number of Fr ~ 7.34)" (seen in
  search snippets of the abstract; NOT verified in the body). [S2 page](https://www.semanticscholar.org/paper/5bce2380f5cd2bc3f896588fe061d02fe60ca646)
- Hyun, Lee, Park, Kim 2016 IJRR "Trot-to-gallop transition and subsequent gallop on the MIT Cheetah I": closed access (S2 API
  openAccessPdf status CLOSED). Abstract only: "throw-and-catch" transition linearly varying control parameters between two
  stable limit cycles (trot, gallop). No numbers available to me.
- Di Carlo et al. 2018 IROS (Cheetah 3 convex MPC) and Seok et al. 2015 TMech: DSpace bot check (see above). Gait timing
  for MIT's MPC taken from the open-source code instead (A14).
- Katz, Di Carlo, Kim 2019 ICRA (Mini Cheetah): closed. Abstract only: trot, trot-run, bound, pronk "to speeds of up to
  2.45 m/s" with cMPC.
- Bledt et al. 2018 IROS (Cheetah 3 design): not opened.
- Raibert 1990 J. Biomech "Trotting, pacing and bounding by a quadruped robot": no free full text found.
- Talebi et al. 2000 (Scout II ISER) and Poulakakis, Smith, Buehler 2005 IJRR: not opened (ICRA04 / BC02 / IJRR06 used instead).
- Jin et al. 2022 Nature MI (IRRL) paper body: not opened by me (repo read; the team's notes cover the reward schedule).
- Boston Dynamics (Cheetah, WildCat), ANYbotics ANYmal, Unitree, Deep Robotics speed records: no technical primary source with
  gait timing found; nothing recorded here.

## B. Summary table (robot, fastest gait, timing, controller, spec, top speed, limit)

Froude Fr = v^2 / (g h). "(calc)" = my arithmetic from the paper's own numbers; "n/r" = not reported in what I read.

| Robot (mass) | Fastest gait | Freq / duty / phases | Flight | Pitch | Controller; how gait was specified | Top speed (Fr) | Speed limited by | Source |
|---|---|---|---|---|---|---|---|---|
| MIT Cheetah 2 (team note) | bound | T_sw fixed 0.22 s, stance length 0.4 m, T_st = L/v (calc at 6.4 m/s: T_st 0.0625 s, per-leg cycle 0.28 s ~3.5 Hz, duty ~0.22) | 2 aerial phases | [-0.26, 0.13] rad | model-based, time-based gait + impulse scaling | 6.4 m/s treadmill (Fr 7.1) | roll instability / treadmill wall | cheetah2_bounding.md |
| MIT Cheetah 1 | trot-run | n/r (paper not opened) | n/r | n/r | model-based hierarchical impedance | 6 m/s, Fr 7.34 (abstract only) | n/r | A19 |
| Mini Cheetah, Cheetah 3 cMPC | trotRunning / bound / gallop (same timing) | 10 segments x 27 ms (MC) / 33 ms (C3): ~3.7 / ~3 Hz, duty 0.4; bound offsets (5,5,0,0); gallop (0,2,7,9) | 20 % (two 0.1-cycle flights) | n/r | convex MPC; fixed gait table in code | Mini Cheetah 2.45 m/s (abstract only) | n/r | A14 |
| Mini Cheetah RL (Ji 2022) | n/r ("changes gait patterns over speeds") | n/r | n/r | n/r | RL, air-time reward only | 3.75 m/s outdoors | n/r | A12 |
| Mini Cheetah RL (Margolis 2022, team note) | n/r | n/r | n/r | n/r | RL, air-time bonus | 3.9 m/s (Fr 5.1) | motor / sim gap | rapid_locomotion.md |
| KAIST HOUND 45 kg (team note) | diagonal-pair (trot-like), 0.25 s cycle | ~4 Hz | n/r | n/r | RL, contact-pattern reward, MOR torque clip | 6.5 m/s treadmill | motor operating region | hound.md |
| KAIST HOUND (barrier) | rotary gallop | T_sw 0.36 s fixed, T_st = 0.63/v (calc 0.135 s at 4.67, ~2 Hz, duty ~0.27); phases [0, 0.4T_st/T, 0.5+0.4T_st/T, 0.5] | yes (n/r %) | Fig. only | RL, clock sin(2pi(t/T+phi)) + log-barrier contact constraint | 4.67 m/s treadmill | n/r | A7 |
| BlackPanther (IRRL code) | trot or bound reference | ref 0.2 s period (5 Hz), duty 0.5; bound [0.5,0.5,0,0] | none in reference | n/r | RL imitation of analytic reference, then relaxed | not verified (paper not opened); config command cap Vx 5.0 | n/r | A15 |
| Unitree A1 (Yang 2021) | fly-trot | 4 Hz, swing 0.6 (duty 0.4), [0, pi, pi, 0] | "p_swing > 0.5" | n/r | gait policy (CMA-ES) over convex MPC; explicit phase clock | 2.5 m/s (= command cap) | not pushed | A1 |
| Unitree A1 (Fu 2021) | bounce / pronk-like | n/r | ~50 % of cycle | n/r | RL, energy reward, no clock | 1.71 m/s, Fr 1.11 | not pushed | A2 |
| Unitree A1 (Bellegarda 2022) | bound / gallop | n/r | n/r | Fig. 7 only | RL, Cartesian foot targets, touchdown-interval reward | 4 m/s sim, 2 m/s hw | motor model, sim-to-real | A4 |
| Unitree A1 (Cheng 2024) | bound, 2 flights | n/r | 2 aerial phases | up to 0.3 rad (SLIP) | model-based QP, passive pitch | ~4 m/s sim, 2 m/s hw | legs collide under body | A9 |
| Unitree A1 model (16 ways, TO) | G2 gallop (G0 no-flight to 5.5) | n/r | G0 none, G2 two | G0 10 deg, G2 ~20 deg range at 5 m/s | trajectory optimisation | G2 6.6 m/s (TO) | hip and knee torque saturation | A18 |
| Go1 (AllGaits) | 9 gaits, best CoT = pace 0.9-3 m/s | CPG omega 0-8 Hz | n/r | n/r | RL over CPG; coupling matrix sets gait | 3 m/s command | n/r | A6 |
| S-Cheetah 20 kg (sim only) | rotary G2 gallop | n/r | 2 aerial phases | spine [-0.5, 0.25] rad | RL, ipsilateral phase-offset reward | 6.9 (Isaac) / 6.0 (MuJoCo); rigid trunk 6.0 / 4.8 | n/r | A8 |
| Scout II | bound / half-bound / rotary gallop | n/r (OCR) | yes | n/r | open-loop touchdown-angle state machine | ~1.3 m/s | motor saturation in stance, stance-brake | A16 |
| DHAV-Hy m36b (own) | trot | 4.08 Hz, duty 0.38-0.39 | 11 % | -1.8 +- 0.8 deg | RL + teacher distillation | peak 6.40, mean 6.24 | knee swing reversal, wheel gap | own_measurements_4dec.md |

## Q1. Which gaits do the fastest legged robots actually use, and how were they specified and controlled?

### Takeaway
On hardware, the fastest results I could verify used diagonal-pair trots (HOUND 6.5 m/s, MIT Cheetah 1 6 m/s from its abstract)
or a bound (MIT Cheetah 2, 6.4 m/s). The faster BP2 result is in the team's own notes. Robot gallops were slower than
the same lab's trot (HOUND gallop 4.67 vs trot 6.5) or were simulation-only (S-Cheetah 6.9 with a spine, 6.0 with a rigid
trunk). Stride frequency sits at 3-5 Hz everywhere. More speed comes from longer stance travel plus a fixed swing time,
not from higher cadence.

### Cited Findings
- HOUND 45 kg: 6.5 m/s treadmill with a reward that pays only when exactly one diagonal pair is down (C_gait = 1.2); gait cycle 0.25 s (4 Hz) at 6.5 m/s; without the gait reward 6.0 m/s on hardware - hound.md lines 16-28, 104-110 ([arXiv 2312.17507](https://arxiv.org/abs/2312.17507)).
- HOUND gallop (different paper, same lab): rotary gallop T = 0.72 s, phases [0, 0.2, 0.7, 0.5] (RH, LH, RF, LF); above 1.75 m/s, T_st = 0.63 m / v and T_sw = 0.36 s fixed; 4.67 m/s with a 0.11 s stance - [arXiv 2409.15780](https://arxiv.org/pdf/2409.15780) Sec III-B, IV.
- MIT Cheetah 2 bound: fixed swing 0.22 s, stance length 0.4 m, so stance = L/v; 6.4 m/s (Fr 7.1); pitch [-0.26, 0.13] rad - team note cheetah2_bounding.md (Park, Wensing, Kim 2017 IJRR).
- MIT open-source cMPC: one fixed-period table, 10 segments of 27 ms (Mini Cheetah) or 33 ms (Cheetah 3). trotRunning, bound, pronk and gallop all use duty 0.4; only the offsets differ (bound (5,5,0,0), gallop (0,2,7,9), FR/FL/HR/HL). The gallop object cannot be selected at run time - [ConvexMPCLocomotion.cpp:23-38, 133-149](https://github.com/mit-biomimetics/Cheetah-Software/blob/master/user/MIT_Controller/Controllers/convexMPC/ConvexMPCLocomotion.cpp), [FSM_State_Locomotion.cpp:24-33](https://github.com/mit-biomimetics/Cheetah-Software/blob/master/user/MIT_Controller/FSM_States/FSM_State_Locomotion.cpp).
- BlackPanther IRRL reference generator: analytic per-leg clock with period 0.2 s and duty 0.5 in both shipped configs. Bound phases [0.5, 0.5, 0, 0]; the default training config uses the bound (GaitType 1) with Vx 5.0. The policy also sees a sin/cos clock - [Environment.hpp:398-409, 964-967, 1772-1841; default_cfg.yaml](https://github.com/WoodenJin/High_Speed_Quadrupedal_Locomotion_by_IRRL).
- How the gait was specified, by family. (a) Time-based tables or clocks: MIT cMPC, Yang 2021 [f, p_swing, theta_i], HOUND barrier sin clock, IRRL analytic reference, Yu 2025 sin/cos phase input. (b) Reward only, no clock: HOUND diagonal-support reward, Ji 2022 and Margolis air-time rewards, Fu 2021 energy reward, Bellegarda 2022 touchdown-interval reward, S-Cheetah ipsilateral phase-offset kernel. (c) Coupled oscillators: AllGaits / CPG-RL coupling matrices. (d) Event-based state machine with touchdown-angle rules: Scout II. Sources: A1-A17 above.
- Frequencies in the fast regime: 3.5-4 Hz (Cheetah 2, calc; HOUND trot 4 Hz; Yang fly-trot 4 Hz; MIT cMPC ~3.7 Hz); IRRL reference 5 Hz; HOUND gallop ~2 Hz (calc). Sources above.

### Inferences
- (inference) "Fixed swing time, stance = stance length / v" is the common timing law of the fast model-based gaits (Cheetah 2 bound, HOUND gallop). It is the explicit form of DHAV-Hy's problem: swing time is bounded by the knee's swing reversal (own_measurements sec 1), so speed must come from stance travel. Stance travel is capped by the same-side wheel gap in a trot.
- (inference) No verified source reports a gallop beating a well-tuned trot or bound on real hardware at the top speed.

### Gaps
- Primary timing of MIT Cheetah 1 trot-running and gallop (Hyun 2014 / 2016): not opened (A19).
- BP2's top-speed gait timing: in the team's own notes, not re-read here.

## Q2. Which papers show a gait change (trot -> bound / gallop, or any other) improving top speed or efficiency, and by how much?

### Takeaway
The evidence that a gait CHANGE raises top speed is thin. Most papers show efficiency gains at moderate speeds, and several show the opposite of the animal pattern: the trot or flying trot beat the gallop.

### Cited Findings
- Fly-trot vs gallop, A1: a gallop forced by limiting the phase offsets was "30% less efficient than the flying trot on our robot, in contrast to animals"; the fly-trot had the lowest CoT above 2 m/s - [arXiv 2104.04644](https://arxiv.org/pdf/2104.04644) Sec 5.2, Fig. 4.
- Trot vs gallop, HOUND: diagonal-pair trot 6.5 m/s (hound.md) vs rotary gallop 4.67 m/s ([arXiv 2409.15780](https://arxiv.org/pdf/2409.15780)). These are different papers and controllers, so this is not a controlled comparison.
- Enforcing a cleaner trot gave +0.5 m/s on HOUND: removing the diagonal-pair reward dropped hardware top speed from 6.5 to 6.0 m/s; the authors' reason is that one motor saturated first - hound.md lines 28, 110.
- Gallop flight count, A1 trajectory optimisation: G2 (two flights) reached 6.6 m/s; G0 (no flight) 5.5 m/s; GG / GE 5.8 m/s. CoT at 5.5 m/s: G2 ~0.5, G0 1.6. Below 1.5 m/s G0 was best (0.18 vs 0.5) - [arXiv 2503.13716](https://arxiv.org/pdf/2503.13716) Sec III-A.
- Pace, Go1 sim: lowest CoT of all nine gaits from 0.9 to 3.0 m/s (walk below 0.9) - [arXiv 2411.04787](https://arxiv.org/pdf/2411.04787) Sec III-A.
- Spine vs rigid trunk, same rotary gallop, sim: 6.9 vs 6.0 m/s (+15 %, Isaac Sim) and 6.0 vs 4.8 m/s (+25 %, MuJoCo) - [arXiv 2605.27909](https://arxiv.org/pdf/2605.27909) Sec IV-A. This is a body change, not a gait change.
- Bound control law, A1 sim: the same bound with a level-trunk ("CoM driving") reference stalled at 0.3 m/s; letting the trunk pitch (LIP) reached 3.0 m/s; SLIP hip height reached ~4 m/s - [arXiv 2405.17579](https://arxiv.org/pdf/2405.17579) Sec III-A. Again a control change within one gait.
- Walk -> trot, A1: lower CoT, lower stride-duration CV and lower lateral DCM offset after the switch. Trot -> pronk over gaps did not lower CoT, and peak forces rose - [arXiv 2306.07419](https://arxiv.org/pdf/2306.07419) Fig. 2-3.
- Energy reward, A1: separate per-speed policies gave walk / trot / bounce; one multi-speed policy "collapse[d] to only two modes: walking and trotting, but trotting at high speeds is not energy-efficient" - [arXiv 2111.01674](https://arxiv.org/pdf/2111.01674) Sec 4.3.

### Inferences
- (inference) For DHAV-Hy, the strongest transferable result is HOUND's: a reward that enforces clean diagonal support was worth +8 % top speed by spreading motor load. The gait-change literature gives no quantified top-speed gain from trot -> bound / gallop on a rigid-trunk robot.
- (inference) The pace's efficiency result (AllGaits) is the only verified data point for a same-side-in-phase gait. It is efficiency to 3 m/s, not top speed.

### Gaps
- Hyun 2016 (MIT Cheetah 1 trot -> gallop) is the obvious source for "gallop beats trot on a robot", and it was not readable.
- No paper found that compares trot and bound top speed on the same rigid robot with the same controller family.

## Q3. Bounds / gallops / half-bounds that keep flight LOW

### Takeaway
Low flight is achievable in a gallop. G0 has no flight at all and was feasible to 5.5 m/s on the A1 model in trajectory optimisation, with a ~10 deg pitch range. It costs speed (about 1.1 m/s less than G2) and energy. Model-based robot bounds and gallops (MIT cMPC, Cheetah 2) used about 20 % flight or more. A bound that keeps the trunk level fails: some pitch is needed for speed.

### Cited Findings
- G0 gallop (no flight): feasible 0.5-5.5 m/s, pitch range 10 deg at 5 m/s, CoT 1.6 at 5.5 m/s. Speed limited by hip and knee torque saturation - [arXiv 2503.13716](https://arxiv.org/pdf/2503.13716) Sec II-A, III-A, III-B.
- GE / GG (one flight): 5.8 m/s, pitch range 12-14 deg; G2 (two flights): 6.6 m/s, ~20 deg - same source.
- MIT cMPC bound / gallop / trotRunning: duty 0.4 with two 0.1-cycle flights (20 % airborne) - Cheetah-Software Gait.cpp + ConvexMPCLocomotion.cpp:23-33.
- MIT Cheetah 2 bound: fixed 0.22 s swing with stance L/v, so the flight fraction grows with speed; pitch stayed within [-0.26, 0.13] rad to 6.4 m/s - cheetah2_bounding.md.
- Half-bound on Scout II: front legs touch down at 17 deg and 32 deg (out of phase), hind legs in phase. It settled within ~1 s, with no timing reference - [BC02](https://bpb-us-w2.wpmucdn.com/sites.udel.edu/dist/2/1060/files/2022/10/BC02-On-the-Dynamics-of-Bounding-and-Extensions-Towards-the-Half-Bound.pdf) Sec 6.
- Bound pitch is "unavoidable" and must be guided, not suppressed: suppressing it capped the A1 bound at 0.3 m/s; allowing 0.15-0.3 rad unlocked 3-4 m/s - [arXiv 2405.17579](https://arxiv.org/pdf/2405.17579) Sec III-A.
- Bounding with double stance (low flight) occupies a smaller part of the fixed-point set at higher speed. Passive stability needs sufficiently high speed and pitch rate - [IJRR06](https://nereus.mech.ntua.gr/pdf_ps/IJRR06.pdf) p.~1250; BC02 Fig. 6.

### Inferences
- (inference) For DHAV-Hy, a low-flight bound or half-bound means accepting roughly 10-15 deg of trunk pitch range (the G0 / GE values on a 12 kg robot; Cheetah 2 ±0.1-0.26 rad). The team lead said bound pitching is acceptable.
- (inference) The half-bound (hind pair in phase, front pair split) is a natural fit for the wheel-gap problem: same-side front and hind wheels are no longer in strict opposition. Scout II produced it with a single rule, a touchdown-angle difference between the front legs. This is untested on any wheeled robot.

### Gaps
- Duty factors and flight fractions per speed for G0 / GE were not in the 16-ways text (figures only); its code repo was not opened.
- No hardware half-bound speed numbers found (Scout II ~1.3 m/s class only).

## Q4. Robots that switch gait with commanded speed

### Cited Findings
- Yang 2021 (A1, hardware): learned walk < 0.9, trot 0.9-1.8, fly-trot >= 1.8 m/s; f and p_swing rise with speed; 5/5 success on abrupt speed changes - [arXiv 2104.04644](https://arxiv.org/pdf/2104.04644) Sec 5.2-5.3, Fig. 6a.
- Fu 2021 (A1, hardware): walk / trot / bounce experts distilled into one velocity-conditioned policy; L2 imitation annealed to 0 over the first 2500 iterations - [arXiv 2111.01674](https://arxiv.org/pdf/2111.01674) Sec 4.3, supp. E.
- Yu 2025 (A1, hardware): trot -> bound -> gallop by a gating network over experts; a manual discrete bound -> gallop switch failed - [arXiv 2502.06676](https://arxiv.org/pdf/2502.06676) Sec 4.
- AllGaits (Go1): any gait at any speed by swapping the CPG coupling matrix; the user chooses, the policy does not - [arXiv 2411.04787](https://arxiv.org/pdf/2411.04787) Sec III-D.
- HOUND barrier: gait timing scales with command above 1.75 m/s (T_st = L/v), so the transition is continuous by construction - [arXiv 2409.15780](https://arxiv.org/pdf/2409.15780) Sec III-B.
- MIT Cheetah 1 trot -> gallop "throw-and-catch" (linearly varying control parameters): abstract only (A19).

### Inferences
- (inference) Every working speed-triggered switch above used either a clock / oscillator that the controller owns, or experts blended or distilled into one student. DHAV-Hy has no clock input, so its option is the second: a teacher whose gait depends on the command, distilled into one student. Fu and Yu show the naive alternatives fail: multi-speed RL from scratch, and a discrete policy swap.

## Q5. What limited top speed (as stated by the sources)
- Motor torque-speed envelope: HOUND (MOR; without it the robot fell at 5 m/s), hound.md; A1 TO gallops ("hip and knee torque saturation"), [2503.13716](https://arxiv.org/pdf/2503.13716); Scout II (motor saturation right after touchdown), [IJRR06](https://nereus.mech.ntua.gr/pdf_ps/IJRR06.pdf) Sec 6; Bellegarda 2022 (torque not achievable on hardware, motor dynamics at the boundary), [2103.06484](https://arxiv.org/pdf/2103.06484) Sec IV-5.
- Leg collision under the body at speed in a bound (A1, ~4 m/s); fixed by front track narrower than hind - [2405.17579](https://arxiv.org/pdf/2405.17579) Sec III-A.
- Trunk-attitude control fighting the gait (level-trunk bound stalled at 0.3 m/s) - same source.
- Roll instability (Cheetah 2 at 6.4 m/s) - cheetah2_bounding.md.
- Command / training cap rather than the robot: Yang 2.5 m/s, Fu 1.5 m/s, AllGaits 3 m/s, Ji 3.5 m/s curriculum cap.

## Overall inference for DHAV-Hy (all marked inference; for the coordinator)
1. Published fast robots pair a fixed swing time with stance = stance length / speed. DHAV-Hy's swing is knee-bound (34-35 % of the dash at >= 95 % torque, mostly in swing). A gait change helps only if it lengthens stance travel without closing the wheel gap, or if it moves the push onto the hind thighs (6 % used).
2. The candidates that fit "low flight, pitch allowed" are a half-bound or low-flight bound / transverse gallop (G0 / GE class: ~10-14 deg pitch range in the A1 study). The literature gives no top-speed gain for them over a good trot on a rigid robot. Their case here rests on the robot-specific wheel-gap and hind-thigh arguments, not on published speed gains.
3. On specification: every robot bound / gallop that worked had either a timing reference (clock, table, analytic generator) or an event / angle rule set (Scout II). Pure reward without a clock produced bounds only at low speed (Fu, Bellegarda) or a gallop in sim with an explicit phase-offset reward (S-Cheetah). This supports a TEACHER for gear 3 (time- or event-based, with the Cheetah 2 / HOUND timing law and Scout II style touchdown-angle splits), distilled into the clock-free student. Mixing teachers per command range follows Fu (distil per-speed experts, anneal imitation) and Yu (avoid discrete switching).
4. A level-trunk constraint must not be imposed in the bound teacher (Cheng 2024: 0.3 m/s cap). This matches the team's planar-rig failure, where the first front stance alone gave ~6.5 rad/s of pitch rate.
5. Front track narrower than hind track solved under-body leg collision in an A1 bound (Cheng 2024). This is the same fix as own_measurements 3(a).

