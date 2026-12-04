# Gait induction methods: getting a bound / half-bound into a clock-free policy, switched on by speed

(Researcher notes, 4 Dec 2026. Work in progress; appended source by source. Builds on reports/Fast legged gait RL
literature.md and reports/Clockfree gaits contact and energy.md: Bellegarda 2021, CPG-RL / AllGaits, Shao 2022 reward,
Yang 2021 gait-policy-over-MPC, Siekmann reward summary, WTW, HOUND, STL, Kim, DeFazio are already summarised there and
are only cited here.)

Reading status legend: FULL = paper body read (methods + results); PART = named sections only; CODE = repo files read;
ABS = abstract only (no conclusions drawn); FAIL = could not open.
Robot facts used in inferences come from 00_robot_context.md and own_measurements_4dec.md (same folder).

## Q1. Clock-free gait specification: what actually works without a phase input?

### Takeaway
Every published bound / gallop that is speed-switched in ONE policy either has a phase input (CPG, clock, reference
frames) or got its gait from a teacher / prior; the only clock-free routes that produced non-trot gaits are (a) energy
minimisation with ONE fixed speed per policy, (b) AMP style reward from reference clips, and (c) a clock that lives
in the REWARD only while the actor sees none, bootstrapped by pre-fitting a scripted bound controller.

### Cited Findings
- Energy route: r = -20|vx - vx*| - |vy|^2 - |wyaw|^2 - 0.04 tau.qdot + 20 vx*; one policy per target speed gave walk
  0.375 / trot 0.9 / "bounce" 1.5 m/s on A1; observation had binary foot contacts; a single multi-speed policy
  "collapses to walk and trot" — the multi-speed policy was obtained only by distilling the fixed-speed experts (L2
  loss annealed to 0 over 2,500 epochs, then 2,500 RL epochs) — [Fu et al. 2021, Sec. 2.4, 4.2, 4.3, App. E](https://ar5iv.labs.arxiv.org/html/2111.01674)
- Clock only in the reward: gait term -50 sum_i S(t + delta_i) G(i,t), S = square-ish wave, hind offset pi/(2w);
  actor has no clock ("not time-based"); without pre-fitting a Raibert-style bound controller the RL policy "stayed in
  place", pre-fit alone fell, pre-fit + RL bounded (0.75 m/s peak, 22 kg robot) — [arXiv 2011.00446, Sec. 2.1, 2.4, 4.1](https://arxiv.org/html/2011.00446)
- AMP: r = 0.35 r_task + 0.65 r_style, style from a discriminator on (s, s') transitions, actor sees no phase;
  pace -> canter switch as the command rises 1 -> 2 m/s from 4.5 s of dog mocap — [Escontrela et al. 2022, Sec. III-F, IV](https://ar5iv.labs.arxiv.org/html/2203.15103)
- Periodic reward composition requires the clock in the observation; the paper argues it keeps the MDP stationary;
  no no-clock ablation is reported — [Siekmann et al. 2021, Sec. III-B](https://ar5iv.labs.arxiv.org/html/2011.01387)
- CPG-based gait transitions (trot <-> pronk) all feed oscillator phases back to the policy — [Shafiee et al. 2306.07419, Fig. 1, Eq. 1-4](https://ar5iv.labs.arxiv.org/html/2306.07419); [Shao et al. 2022, Sec. III-D](https://ar5iv.labs.arxiv.org/html/2201.00206)
- Earlier own result: contact-template reward without clock bought no half-bound in 750 updates — 00_robot_context.md.

### Inferences
- (marked) A pure clock-free reward for a bound on this robot has no published precedent at any speed above ~1.7 m/s;
  treat it as the low-probability option.
- (marked) The workable clock-free specification is "privileged clock in the reward / critic, none in the actor",
  started from a pre-fit to a teacher (2011.00446 pattern). For a mid-episode switch, re-zero the reward clock at a
  physical event (first front-pair touchdown after the command crosses the threshold).

### Gaps
- No source tests asymmetric actor-critic where only the critic sees the clock, for quadrupeds.
- No source reports which history length suffices to infer gait phase (closest: Barkour's "longer context helps").

## Q2. Scripted bounding controllers as teachers: what stabilises pitch?

### Takeaway
Pitch in a bound is stabilised either passively (dimensionless pitch inertia chi = I/(m d^2) < 1) or by an active
front-rear phase / energy coupling; our robot's chi from the whole-robot numbers is ~1.11, the side where the template
says the PRONK is passively stable and the bound needs active coordination. Speed is set by a Raibert touchdown-angle
rule per pair.

### Cited Findings
- chi < 1: anti-phase (bound) preflexively stable with no coordination feedback; chi > 1: in-phase (pronk) preflexively
  stable; bound at chi >= 1 needs the phase controller w_i = (-1)^(i-1) k_d (z1dot - z2dot) sin(psi_i), k_d > 0; the
  attitude controller k_p(z1 - z2) + k_d(z1dot - z2dot) stabilises the pronk instead — [De & Koditschek 2018, Eq. 9, 10, 13, Table 3](https://kodlab.seas.upenn.edu/wp-content/uploads/2018/06/avg_two_vh_final.pdf)
- Leg force per pair: spring + damping beta + energy injection k_a cos(psi) (Minitaur: w 51.6 rad/s, beta 4, k_a 7.4 N,
  d 0.2 m, m 5 kg); fore-aft by per-pair touchdown angle (neutral point + speed-error term); max 1.92 m/s (4.8 body
  lengths/s), stride ~3 Hz, stance 109 +- 7.5 ms; at higher energy "pitch oscillations ... get out of synchronization
  with the leg touchdowns" — [De & Koditschek 2018, Sec. 2.1.3, 4, App. A.5.1](https://kodlab.seas.upenn.edu/wp-content/uploads/2018/06/avg_two_vh_final.pdf)
- Scout II (20.9 kg, I 1.3 kg m2, 2L 0.552 m): fixed touchdown angle in flight + stance sweep gives stable bounding up to
  1.3 m/s; passive fixed points need matched pitch rate (e.g. 145.9 deg/s at 1.39 m/s); no passive stability at 1 m/s,
  self-stable at higher speeds for a band of pitch rates; pronk-like (low pitch rate) "more unstable"; experiments
  stable at ~1/3 of predicted speeds — [Poulakakis et al. 2006, Table 1, Sec. 1, 5.1, 6](https://nereus.mech.ntua.gr/pdf_ps/IJRR06.pdf)
- A Raibert-style FSM bound controller worked as a pre-fit teacher for a 22 kg robot; the scripted controller itself
  failed on a 4 cm profile while the RL-refined student passed — [arXiv 2011.00446, Sec. 2.3, 4.2](https://arxiv.org/html/2011.00446)

### Inferences
- (marked) chi = 1.27 / (22.9 x 0.2235^2) = 1.11 using whole-robot pitch inertia and half hip-to-hip distance. With legs
  65 % of the mass the template's massless-leg assumption is poor; measure trunk-only and stance-loaded effective chi
  before concluding. If chi > 1 holds, an open-loop bound will drift toward pronking or tumble, which matches the
  planar-rig failure (0.35 s, 6.5 rad/s pitch rate).
- (marked) Scout II's fixed points span pitch rates up to ~8.7 rad/s at 1-4 m/s, so 6.5 rad/s is not itself fatal; the
  missing piece in the rig was a closed-loop rule tying the next pair's touchdown angle and push to the pitch state.
- (marked) Teacher design that follows the literature: per pair, touchdown angle = f(speed, pitch, pitch rate)
  [Raibert / Scout II]; stance = max-torque thigh sweep with knee extension; plus a phase controller of Eq. 9 type
  (push the lagging pair harder); start from a state on the cycle, not from level trotting.

### Gaps
- Raibert 1990 "Trotting, pacing and bounding by a quadruped robot" (J. Biomech.) not opened.
- Talebi / Poulakakis 2005 Scout II controller paper: ResearchGate PDF returned 403; controller details only via the
  2006 paper's summary.
- No scripted bound for a ~20 kg robot above ~4 m/s was found.

## Q3. Trajectory optimisation / MPC teachers and how to close the loop

### Takeaway
TO / MPC teachers in the literature are always closed by a tracking layer that SEES the plan's phase (mode schedule,
time-left-in-phase, future reference frames); none produced a clock-free student directly. For us a TO bound would
need TO -> phase-conditioned tracker -> distillation, two layers more than a scripted teacher.

### Cited Findings
- MPC-Net multi-gait: student gets per-leg phase from the MPC mode schedule; rollouts from pi_b = alpha pi_MPC +
  (1 - alpha) pi, alpha annealed 1 -> 0; plain BC survives 6.8 s vs 18.9 s (MPC-Net) at z-scale 4; trot and static
  walk only — [Reske et al. 2021, Eq. 9, 26-27, Table III](https://ar5iv.labs.arxiv.org/html/2103.14331)
- DTC: TO re-solved at each touchdown inside training; policy observes desired contact state and time left in phase;
  trot only; 90,000 epochs, 2 weeks to converge — [Jenelten et al. 2024, Table 2-3, Methods](https://arxiv.org/html/2309.15462)
- TOWR templates: bound stand 0.3 / flight 0.1 / stand 0.3 / flight 0.1 s; output is a centroidal plan, not joint
  actions — [towr/src/quadruped_gait_generator.cc](https://github.com/ethz-adrl/towr)
- Fastest legged result (BP2, 10.74 m/s outdoors) is a trot whose RL policy observes a gait phase and imitates a
  kinematic generator before relaxation — [arXiv 2609.13290, Methods / Supp. RL training](https://arxiv.org/html/2609.13290v1)

### Inferences
- (marked) The cheapest "TO teacher" for us is the existing CMA-ES rig search, upgraded with the Q2 closed-loop rules
  (touchdown angle from pitch state, phase controller), then wrapped as a privileged scripted teacher.

### Gaps
- Di Carlo et al. 2018 convex MPC (Cheetah 3 gallop 2.5 m/s, per search snippet only): PDF blocked (HTTP 429); not read.
  MIT Cheetah 2 bounding is already in the team's notes (cheetah2_bounding.md).

## Q4. Motion imitation: can a bound reference without mocap be imitated?

### Takeaway
Yes for the reference (non-physical keyframes were enough for Peng 2020), but imitation policies observe future
reference frames, which our contract forbids; the clock-free variant is AMP (style discriminator on transitions).

### Cited Findings
- Peng 2020 reward 0.5 pose + 0.05 vel + 0.2 end-effector + 0.15 root pose + 0.1 root vel, with exponential scales 5,
  0.1, 40, 20/10, 2/0.2; observes reference poses at t+1, +2, +10, +30; artist animations "generally not physically
  correct" were usable; no bound / gallop, "large jumps and runs" not learned — [Peng et al. 2020, Eq. 4-9, Sec. IV, VII](https://ar5iv.labs.arxiv.org/html/2004.00784)
- AMP results and weights — see Q1 — [Escontrela et al. 2022](https://ar5iv.labs.arxiv.org/html/2203.15103)

### Inferences
- (marked) Reference source for us: a few seconds of a scripted / rig bound (Q2) or of the trot policy at speed. AMP
  then needs no clock; but its discriminator judges style on transitions only and was tested <= 2 m/s.

### Gaps
- Jin et al. 2022 IRRL (Nature MI) full text not opened; code README only.

## Q5. Gait switching by speed: mechanisms that blend gaits

### Takeaway
Published switches use either a phase-carrying CPG whose offsets move continuously over 4-5 strides, or a gate over
frozen experts (parameter blending, MELA; multiplicative composition, Yu 2025); hard instantaneous switching at the
wrong phase failed on hardware.

### Cited Findings
- MELA: 8 experts, gate softmax blends expert WEIGHTS; gates trot vs fall recovery, not gaits by speed; trot expert has
  a phase vector and a reference trajectory reward (0.416) — [Yang et al. 2020, Eq. 2-5, Tables S4-S5](https://arxiv.org/abs/2012.05810)
- Yu 2025: frozen trot / bound / gallop experts with phase inputs; gate composes multiplicatively; switch thresholds
  found by CMA-ES; manual discrete switching failed (bound -> gallop shutdown; trot -> bound at a bad phase: rear knees
  near the ground) — [arXiv 2502.06676, Sec. 2.2, 4.4, Fig. 10](https://arxiv.org/html/2502.06676v1)
- Shao 2022: transition by swapping coupling matrix, overshoot k = 0.5; trot -> bound ~1.3 s at 0.5 m/s — [ar5iv 2201.00206, Eq. 4-5, Sec. IV-C](https://ar5iv.labs.arxiv.org/html/2201.00206)
- Viability, not energy, drove trot -> pronk at gaps (CoT 0.84 -> 0.93 across the switch) — [Shafiee et al., Table 1](https://ar5iv.labs.arxiv.org/html/2306.07419)
- Transition-net switching between separate policies at score > 0.95, slow gaits only — [Christmann et al. 2023, Sec. III-IV](https://arxiv.org/html/2306.08224)
- Barkour generalist distilled from specialists gives "smooth transitions among different behaviors including
  different gaits"; state-machine switching "may exhibit jerky motions" — [Caluwaerts et al. 2023, Sec. V-VI](https://ar5iv.labs.arxiv.org/html/2305.14654)

### Inferences
- (marked) Under one-network deploy, the transition should be learned by distillation of a TEACHER that switches at a
  chosen event and morphs timing over a few strides (Shao-like), with BC labels from the trot policy below the threshold
  and from the bound teacher above it (command-gated BC, which the team already runs).

### Gaps
- No published speed-gated trot -> bound switch inside a single clock-free policy.

## Q6. Distilling a teacher gait into a clock-free student

### Takeaway
DAgger-style mixing (teacher share annealed 1 -> 0) plus an RL term beats pure BC; offline BC from specialists into a
clock-free 0.3 s-context Transformer worked for slow skills; nothing published removes a clock between teacher and
student.

### Cited Findings
- Annealed mixing and BC-vs-Hamiltonian robustness gap — [Reske et al. 2021, Eq. 9, Table III](https://ar5iv.labs.arxiv.org/html/2103.14331)
- Fu 2021 annealed L2 to experts then pure RL — [Fu et al. 2021, App. E](https://ar5iv.labs.arxiv.org/html/2111.01674)
- Barkour: 10.36 M steps offline BC, context 15 (0.3 s); MLP much worse than Transformer; longer context helps; 1 %
  data insufficient — [Caluwaerts et al. 2023, Fig. 11, Table VI](https://ar5iv.labs.arxiv.org/html/2305.14654)
- STRIDER: L = (1 - alpha) L_PPO + alpha (L_rec + beta L_align); student KEEPS phase inputs (corrects the 4 Nov
  report) — [arXiv 2609.23483, Eq. 16, Sec. III-D](https://arxiv.org/html/2609.23483)

### Inferences
- (marked) Our 6 frames = 0.12 s = ~half a 245 ms trot stride; a bound stride of 0.25-0.3 s (Shao T = 0.3 s) would be
  ~40-50 % covered. Phase ambiguity risk: within 0.12 s, front-stance and hind-stance moments of a bound may look
  alike except for the sign of pitch rate and which legs are loaded (joint torques / knee deflection); a bound is
  easier to disambiguate from IMU pitch than a trot (large pitch oscillation), which may help a clock-free student.
- (marked) Keep the teacher's phase out of the student's labels' timing ambiguity: start each BC episode from teacher
  states with random phase (reference state initialisation, Peng / Shao) so the student learns phase from state.

### Gaps
- No source measured the minimum proprioceptive window needed to infer gait phase.

## Q7. Pure-reward routes that produced bounds / gallops

### Takeaway
Found: energy-minimisation per fixed speed (A1 "bounce" at 1.5 m/s), Cartesian-action high-speed running (Bellegarda
2021, already in the 7 Nov report), contact-pattern / phase rewards with clocks (Yu 2025, Shao 2022, earlier report).
None at our speed and none clock-free in both actor and reward without a teacher.

### Cited Findings
- [Fu et al. 2021](https://ar5iv.labs.arxiv.org/html/2111.01674) (Q1); [Yu et al. 2025 Table 1-2](https://arxiv.org/html/2502.06676v1) (gait weights: ref-contact 0.476, velocity 0.170, orientation 0.068, height 0.068, yaw 0.068, body contact 0.048, foot placement 0.034, swing/stance 0.034, torque 0.017, joint vel 0.017).

### Gaps
- Bellegarda CPG-RL / Robust high-speed running repos not re-read here (already in the 7 Nov report).

## Q8. Recipes worth a shot for this robot (inference, marked; costs are rough)

| # | Recipe | Evidence | Cost | Main risk |
|---|---|---|---|---|
| R1 | Scripted closed-loop bound teacher (per-pair Raibert touchdown angle from speed + pitch + pitch rate; max-torque stance sweep; Eq. 9 phase controller) built on the rig, then wrapped as privileged teacher -> BC-in-PPO DAgger, command-gated above the threshold | 2011.00446 (same mass, same pipeline, worked at 0.75 m/s); De & Koditschek; Scout II | Medium: rig + controller tuning (days), then the team's standard distillation run | No published scripted bound near 6 m/s; chi ~1.1 says pitch must be actively held; wheel-gap / knee-swing limits unknown for a bound |
| R2 | Same as R1 but teacher = PPO policy WITH a privileged clock (clock in teacher obs + Siekmann/Shao-style contact-phase reward with bound offsets), then distil to the clock-free student | Shao, Yu 2025, Siekmann (all need clocks), Fu 2021 distillation | Medium-high: one extra RL training for the teacher | Teacher may also lose the gait in PPO; distillation phase ambiguity at 0.12 s |
| R3 | Clock only in reward / critic, actor clock-free, warm-started by BC from R1 teacher, clock re-zeroed at the switch event | 2011.00446 | Low extra over R1 | Untested for mid-episode switches |
| R4 | AMP style reward from a few seconds of teacher bound + current trot clips, task reward = speed tracking | Escontrela 2022 (pace -> canter by speed, no clock) | Medium: add discriminator | Tested <= 2 m/s; style only on transitions; may keep the trot |
| R5 | Fixed-speed experts (trot below, bound-teacher-derived above) distilled with annealed L2 then pure RL | Fu 2021 App. E | Low if experts exist | Pure RL tail has repeatedly lost gaits for this team |
| R6 | Gated experts in one exported network (trot frozen + bound expert, gate on speed command) | MELA, Yu 2025 | Medium | Parameter / output blending mid-stride untested; contract allows one network only |
| R7 | Pure clock-free reward (contact symmetry / pair-synchrony) | none at speed; own 750-update null | Low | Low probability |
| R8 | TO (TOWR-like) -> phase-conditioned tracker -> distillation | DTC, MPC-Net | High | Two extra layers; trot-only precedents |

## Source log (reading status + raw extractions, appended as read)

### S1. Fu, Kumar, Malik, Pathak 2021, "Minimizing energy consumption leads to the emergence of gaits" (A1) — FULL (ar5iv HTML of arXiv 2111.01674, body + appendices)
URL: https://ar5iv.labs.arxiv.org/html/2111.01674
- Reward (Sec. 2.4, Eq. 3-5): r = r_forward + a1 r_energy + r_alive; r_forward = -a2 |vx - vx*| - |vy|^2 - |w_yaw|^2;
  r_energy = -tau^T qdot (summed over 12 motors); a1 = 0.04, a2 = 20 "across all settings"; alive bonus = 20 x vx*.
  No clearance / air-time / gait / smoothness terms.
- Obs (Sec. 3, App. A): 30-d = q (12), qdot (12), roll, pitch, 4 BINARY FOOT CONTACTS, + a_{t-1}. No clock. Action =
  delta joint targets around stand, limits HAA +-0.15, HFE +-0.4, KFE +-0.4 rad. Kp 55, Kd 0.8 (hardware; sim Kp
  50-60, Kd 0.4-0.8). Policy 100 Hz, sim dt 2.5 ms.
- Gaits (Sec. 4.2): ONE POLICY PER FIXED TARGET SPEED: walk at 0.375, trot at 0.9, "bounce" at 1.5 m/s (real speeds
  0.396 / 0.914 / 1.714). The 1.5 m/s gait has ~half the cycle in flight; App. B.1: it gallops for the first seconds
  and then bounces (4 legs land together, i.e. pronk-like, not a bound).
- Termination (App. A): height < 0.28 m, |roll| > 0.4 rad, |pitch| > 0.2 rad. 15,000 iterations x 100k transitions
  (1.5 B samples, ~24 h, 1 GPU), PPO lr 5e-4, gamma 0.998, std floor 0.2, MLP 3x128. Uneven fractal terrain needed:
  on flat ground "all trials converge to unnatural, unstable gaits" (Sec. 4.4, App. C, 10 trials).
- KEY FOR US: naive multi-speed training "collapses to walk and trot" (Sec. 4.3). The variable-speed policy was made by
  DISTILLING the 3 fixed-speed experts: L2 imitation loss to the expert for the current command, linearly annealed to
  zero over the first 2,500 epochs, then 2,500 epochs of RL alone (Sec. 4.3, App. E). Command resampled every 200
  steps from 0.375-1.5 m/s; student sees a 20-step history + adaptation latent (App. E). Transition shown only in a
  video, no quantitative transition result (Sec. 4.3).
- Without the energy term: high-frequency tapping; at high speed the sim robot falls after 4 s (Sec. 4.4, Fig. 8).
- Inference for this robot (marked): the energy route gives a gait per speed only when the policy is trained at that
  one speed; to switch by speed they needed expert-per-speed + annealed distillation, which is exactly the team's
  proven BC-in-PPO tool. Their |pitch| > 0.2 rad termination would forbid a bound's pitching; note it. Their
  observation has contact flags, ours does not.

### S2. Shafiee, Bellegarda, Ijspeert, "DeepTransition: viability leads to the emergence of gait transitions..." (arXiv 2306.07419; the Nature Comms 2024 version is titled "Viability leads to...") — PART (ar5iv HTML first 100k chars = body; supplementary with reward weights NOT available)
URL: https://ar5iv.labs.arxiv.org/html/2306.07419
- Architecture (Fig. 1, Eq. 1-4): policy (MLP 512-256-128) -> per-leg amplitude/phase CPG oscillators -> foot
  positions -> IK -> joint PD. Policy at 100 Hz outputs mu_i, omega_i per leg (+ 4 x-offsets for gaps). On flat ground
  the gait is IMPOSED by a phase-bias matrix (coupling w_ij = 1); for gaps coupling is 0 so gait is free. The oscillator
  phase is fed back as observation (so the CPG is the clock). Observation includes foot contact booleans.
- Reward: viability (progress / tracking), CoT, peak contact force, orientation; weights given only as high / medium
  (~50 %) / low (~1 %) in the text; numbers deferred to the supplementary (not read).
- Result: trot -> pronk emerges before gaps and pronk -> trot after; CoT ROSE 0.84 -> 0.93 at the transition
  (Table 1), so the authors argue viability, not energy, drives it. Forcing walk / trot / bound coupling for gaps gave
  48 / 13 / 25 % success. Speeds 1-1.5 m/s (sim), 1.3 m/s hardware. No speed-triggered bound / gallop reported.
- Inference (marked): not usable as-is (needs a CPG = clock in the action space and contact booleans); its only
  transferable idea is that a gait switch emerges when the current gait becomes non-viable, which for us would mean
  making the trot fail (e.g. a wheel-gap or flight constraint) above the threshold speed.

### S3. Peng et al. 2020, "Learning agile robotic locomotion skills by imitating animals" (Laikago) — FULL (ar5iv HTML of arXiv 2004.00784)
URL: https://ar5iv.labs.arxiv.org/html/2004.00784
- Reward (Eq. 4-9): r = 0.5 r_pose + 0.05 r_vel + 0.2 r_ee + 0.15 r_rootpose + 0.1 r_rootvel; r_pose = exp(-5 sum
  ||dq||^2), r_vel = exp(-0.1 sum ||dqdot||^2), r_ee = exp(-40 sum ||dx_ee||^2) (feet relative to root),
  r_rootpose = exp(-20||dx_root||^2 - 10||dq_root||^2), r_rootvel = exp(-2||dv_root||^2 - 0.2||dw_root||^2).
- Phase: NO clock variable, but the policy observes FUTURE REFERENCE POSES at t+1, t+2, t+10, t+30 steps (~1 s) — the
  reference itself plays the clock. State = 3 past poses + 3 past actions. Policy 30 Hz, low-pass-filtered PD targets.
- References: dog mocap retargeted with IK on feet / hips, AND artist keyframe animations, which the paper says "are
  generally not physically correct" — so the reference need not be physical or from mocap.
- Skills: dog pace, dog trot (1.08 m/s real), backwards pace / trot, spin, side-steps, turn, hop-turn, running man.
  No bound / gallop. "Large jumps and runs" were not learned (limitations). ~200 M samples PPO.
- Inference (marked): the motion-imitation recipe needs the reference phase as input (future frames), which our deploy
  contract forbids; it would only serve to train a privileged TEACHER (with the reference in its observation) that is
  then distilled into the clock-free student.

### S4. Siekmann et al. 2021, "Sim-to-real learning of all common bipedal gaits via periodic reward composition" (Cassie) — FULL body (ar5iv 2011.01387); reward table read via the extraction; numbers below only where printed
URL: https://ar5iv.labs.arxiv.org/html/2011.01387
- Mechanism (Sec. III-B, Eq. 1): each phase i is a binary indicator I_i(phi) whose start A_i and end B_i are von Mises
  random variables (shared concentration kappa, value not printed). Reward = sum_i c_i E[I_i(phi)] q_i(s) + beta, used
  in expectation (smooth kernels). Swing: c_frc = -1 (penalise foot force), c_spd = 0; stance: c_spd = -1 (penalise foot
  speed), c_frc = 0. Swing length r, stance 1 - r. q_frc = 1 - exp(-w ||F||^2 / 100) (Table II).
- Clock: the policy observes sin(2 pi (phi + theta_L)/L), sin(2 pi (phi + theta_R)/L) plus r. NO ablation without the
  clock; the paper argues the clock is needed to keep the MDP stationary. LSTM 2 x 128, 40 Hz, 150 M samples / policy.
- Transitions: varying r with fixed offsets worked (walk -> run, hop air time); varying offsets AND r together "fused"
  gaits or gave asymmetric walking until extra transition terms were added (hop-symmetry, standing). Multi-gait weights
  (Appendix): 0.4 E[R_bipedal] + 0.3 R_cmd + 0.1 R_smooth + 0.1 (w-1) q_standing - 0.1 q_hop-sym + 1. Qualitative only.
- How to do it WITHOUT a clock (inference, marked): the reward may use any privileged signal, only the observation is
  constrained. Two options: (i) keep the clock in the REWARD / critic only (asymmetric actor-critic), the actor must
  then infer phase from its 6-frame history; the risk is the actor cannot lock to an externally imposed phase it does
  not observe (no published test found of this exact setup for quadrupeds); (ii) replace the external clock with a
  phase defined from the robot's own state (e.g. the front-pair touchdown event or the trunk pitch oscillation) so the
  reward is self-referenced: reward the RELATIVE timing of leg events (front pair together, hind pair together, front-
  hind offset ~0.5 stride) rather than absolute phase. This is the contact-template idea that already bought nothing in
  750 updates on this robot (00_robot_context.md), so on its own it is low-probability.

### S5. Yang, Yuan, Li, Komura, Li 2020, "Multi-expert learning of adaptive legged locomotion" (MELA), Science Robotics 5(49) — FULL (arXiv 2012.05810 PDF incl. supplementary Tables S1-S7, text-extracted)
URL: https://arxiv.org/abs/2012.05810
- Structure (Materials and Methods "MELA training procedure", Eq. 2-5, Fig. 6): 8 expert MLPs (2 x 256, ReLU) + a gating
  MLP (2 x 128, ReLU) whose softmax outputs alpha_1..8 BLEND THE EXPERTS' WEIGHTS AND BIASES (W_i = sum alpha_n W_i^n),
  not their outputs; the fused network then maps state to action (tanh output). Everything trained end-to-end by SAC.
- Two stages: stage 1 pre-trains a trotting expert and a fall-recovery expert separately; stage 2 copies each into 4
  experts (2 groups of 4), random-initialises the gate, and co-trains all 9 networks on the combined task.
- Gate input (Table S5): gravity vector, angular velocity, linear velocity, goal position; the fused network gets all
  feedback except the goal.
- CLOCK: the trotting expert observes a 2-D PHASE VECTOR on the unit circle (Methods "State observation", fig. S23) and
  is rewarded for tracking a REFERENCE JOINT TRAJECTORY (weight 0.416 for trotting, 0.167 in MELA) and a reference foot
  contact pattern (0.083 / 0.033) (Table S4). Trot frequency 1.67 Hz; action low-pass filter 5 Hz in sim, 3 Hz on the
  robot. SAC, samples at 25 Hz, PD at 1 kHz. Smoothing loss ||mu(s) - q||^2 added to the actor loss, not the reward (Eq. 1).
- No speed-dependent gait switch, no bound / gallop: the experts are trot and fall recovery; the gate switches between
  locomotion and recovery modes.
- Inference (marked): MELA is the only published multi-expert gating scheme for legged robots found here, and it gates
  SKILLS (trot vs recovery), not gaits by speed. A gait-by-speed variant for us would be: trot expert (current policy,
  frozen or slowly trained) + bound expert (distilled), gate input = commanded speed + proprioception, and blending in
  parameter space. Blending two gaits' weights mid-stride has no published test; the cleaner option under our deploy
  contract (one network) is to distil both experts into ONE student with a command-gated BC target, which the team has
  already done for other skills.

### S6. De & Koditschek 2018, "Vertical hopper compositions for preflexive and feedback-stabilized quadrupedal bounding, pacing, pronking, and trotting", IJRR 37(7) 743-778 — FULL (author PDF from Kod*Lab, text-extracted; Sec. 2-4 and Appendix A.5-A.6 read; some Greek symbols lost in extraction, flagged where it matters)
URL: https://kodlab.seas.upenn.edu/wp-content/uploads/2018/06/avg_two_vh_final.pdf
- Template (Sec. 2.1-2.2): bound = two independent VERTICAL hoppers (front pair, rear pair) on a rigid body. Each leg's
  extension force (Eq. 7-8): u_i = w^2 (rho - z_i) + eps v_i, v_i = -beta zdot - k_a cos(psi_i) + w_i(x): a spring
  (stiffness w^2), damping beta, and energy injection k_a cos(phase) — the hopper's own oscillator phase psi_i is
  computed from its state (height/velocity), not a clock. Phase difference delta = psi_1 - psi_2 (Eq. 6).
- WHAT STABILISES PITCH (Sec. 2.2, Table 3): the dimensionless inertia chi = i_b / (m_b d^2) (Eq. 13; i_b pitch inertia,
  m_b body mass, d half hip-to-hip distance). chi < 1 ("weak coupling"): ANTI-PHASE (bounding) limit cycle is
  preflexively stable with NO coordination feedback (proof Sec. 3.2.3; the mechanism is coupling between the two
  hoppers' relative phase and their energies). chi > 1 ("strong coupling"): IN-PHASE (pronking) is preflexively stable
  (Sec. 3.3.5); bounding there needs the feedback "phase controller" (Eq. 9) w_i = (-1)^(i-1) k_d (z1dot - z2dot)
  sin(psi_i) with k_d > 0 ("suggested" for chi > 1 bounding; proven only for chi = 1, De et al. 2018). Attitude
  controller (Eq. 10): w_i = (-1)^(i-1) [k_p (z1 - z2) + k_d (z1dot - z2dot)] — a virtual pitch impedance that
  stabilises IN-PHASE (pronk), i.e. it fights bounding.
- Robot parameters (Sec. 4): Minitaur, m_b 5 kg, w 51.6 rad/s, rho 0.2 m, beta 4 N/(m/s)/kg, d 0.2 m, k_a 7.4 N, and a
  further parameter printed as 0.75 (symbol lost in extraction; by its position after d it is most likely chi —
  unverified). "SC-Minitaur" = Minitaur with mass moved to make chi > 1.
- Forward speed (App. A.5.1, Eq. 63-64): Raibert-style touchdown angle per hopper, independently front and rear:
  (rho) sin(theta_d) = (pi) xdot / (2 w) + k_xdot (xdot - xdot_des) (two symbols lost in extraction, reconstructed from
  the text "pi/w is the stance duration": neutral point = half the stance travel, plus a speed-error term); hip PD to that absolute leg angle in flight (needs a pitch estimate). Speed estimate from leg kinematics
  (Eq. 64).
- Result: bounding up to 1.92 m/s = 4.8 body lengths/s (Fig. 15), step rate ~3 Hz, stance 109 +- 7.5 ms. Limits named
  by the authors (A.5.1): (a) proprioceptive speed estimate underestimates above ~1.5 m/s -> wrong toe placement ->
  stumbling forward; (b) toe slip; (c) "pitch oscillations can reduce in magnitude, or worse, get out of
  synchronization with the leg touchdowns when a lot of energy is injected at higher traveling speeds". Phase
  controller (9) gave no measurable benefit on preflexively-stable (chi < 1) bounding.
- Inference for this robot (marked): with the coordinator's numbers (pitch inertia 1.27 kg m2 for the WHOLE robot,
  22.9 kg, d = 0.447/2 = 0.2235 m) chi = 1.27 / (22.9 x 0.2235^2) = 1.11 > 1, i.e. on the "strong coupling" side
  where the template predicts the PRONK, not the bound, is the passively stable pairing. Caveat: the template has
  massless legs and here legs are 65 % of the mass, so i_b and m_b should be the trunk-plus-stance-leg effective
  values; trunk alone (8.1 kg) would give a different chi (trunk pitch inertia not in the context file — needs
  measuring). If chi ~ 1.1 holds, a bound teacher must carry an ACTIVE pitch / phase controller (Eq. 9 type: push the
  leading pair harder when the pair-velocity difference says it is ahead), and the earlier planar-rig failure
  (6.5 rad/s pitch rate after the first front stance, open loop) is what the template predicts for open-loop
  bounding at chi > 1. Also note: Minitaur's bound peaked at 1.92 m/s, Froude far below our 6+ m/s regime.

### S7. Poulakakis, Papadopoulos, Buehler 2006, "On the stability of the passive dynamics of quadrupedal running with a bounding gait" (Scout II), IJRR 25(7) 669-687 — FULL (author PDF nereus.mech.ntua.gr/pdf_ps/IJRR06.pdf, text-extracted, Sec. 1-7)
URL: https://nereus.mech.ntua.gr/pdf_ps/IJRR06.pdf
- Scout II (Table 1): m 20.865 kg, pitch inertia I 1.3 kg m2, hip separation 2L 0.552 m, leg rest length 0.323 m, leg
  spring 3520 N/m; one actuator per leg (hip), no knee. -> I/(mL^2) = 1.3 / (20.865 x 0.276^2) = 0.82 (my arithmetic).
  This is the closest published bounding robot to ours in mass and pitch inertia (ours 22.9 kg, 1.27 kg m2, but hips
  0.447 m apart).
- Controller used on the robot (Sec. 1, citing Poulakakis/Smith/Buehler 2005): legs placed at a FIXED touchdown angle in
  flight, sweep back in stance; "stable bounding with speeds up to 1.3 m/s". Murphy & Raibert result quoted (Sec. 2):
  "active attitude control in bounding is not necessary when the body's moment of inertia is smaller than the mass
  times the square of half the hip spacing".
- Passive model results (Sec. 5-6): passive bounding fixed points exist only with matched initial conditions; example
  (Sec. 5.1): touchdown angles (back, front) = (16, 14) deg, fixed point (apex height 0.324 m, pitch 0, 1.39 m/s,
  pitch rate 145.9 deg/s). Pitch is zero at apex and the motion is symmetric about mid double-stance. Fig. 10/12:
  fixed points over pitch rates 0-500 deg/s for 1-4 m/s; higher speed needs larger (flatter) touchdown angles
  (5 m/s: 21-23.75 deg, 7 m/s: 25.75-30 deg in the SLIP section, Fig. 5).
- Stability (Sec. 6, Fig. 13-14): at 1 m/s, 0.35 m apex there is ALWAYS an eigenvalue outside the unit circle (no
  passive stability); "for sufficiently high forward speeds and for a region of pitch rates" the largest eigenvalue
  enters the unit circle (self-stable), in both bound variants (with / without double stance). Pronk-like motions (low
  pitch rate) are "more unstable" than bounding (high pitch rate). Experiments were stable at ~1/3 of the predicted
  speeds (attributed to the stance-brake phase needed for toe clearance, and motor saturation right after touchdown).
- Gait variants (Sec. 4): bound with double stance vs. with a double FLIGHT between back and front stance; at higher
  speeds and pitch rates the robot prefers the variant without double stance.
- Inference for this robot (marked): (1) bounding needs a matched pitch rate at touchdown — Scout II fixed points sit
  at 2.5 rad/s (1.4 m/s) and the families span up to ~8.7 rad/s (500 deg/s) at 1-4 m/s — so the 6.5 rad/s pitch rate
  seen on our planar rig is not in itself disqualifying; what failed there is probably the missing match between
  pitch rate and the touchdown angles of the next (rear) stance, i.e. the rig search had no closed-loop touchdown-angle
  rule and no pitch-rate initial condition. (2) A scripted bound teacher should be built as: per pair, touchdown angle
  chosen from (speed, pitch, pitch rate) [Raibert/Scout-II style], stance sweep at max thigh torque, plus a pitch /
  phase corrector (S6 Eq. 9); it should be started from a state on the cycle (pitch rate matched), not from level
  trotting. (3) Scout II's experimental speed (1.3 m/s) is far below our regime; no published scripted bound for a
  ~20 kg robot above ~4 m/s was found in these two sources.

### S8. Reske, Carius, Ma, Farshidian, Hutter 2021, "Imitation learning from MPC for quadrupedal multi-gait control" (ANYmal, MPC-Net) — FULL (ar5iv 2103.14331)
URL: https://ar5iv.labs.arxiv.org/html/2103.14331
- Gaits: trot and static walk only (+ stance; dynamic diagonal walk in sim). Pace / bound "would need explicit training"
  (Sec. V-C). Student = mixture of E = 8 MLP experts + softmax gate (Eq. 10), OUTPUT blending.
- The policy gets a "generalised time" [phi, phidot, sin(pi phi)] per leg from the MPC MODE SCHEDULE (Eq. 26-27) and
  the state relative to the MPC's desired state (Eq. 28). The paper argues absolute time + state cannot tell which
  legs should move, and lists state-based mode selection as future work (Sec. III-B). => no clock-free result.
- Data: behavioural policy pi_b = alpha pi_MPC + (1 - alpha) pi with alpha annealed linearly 1 -> 0 (Eq. 9; mixture
  rollouts, DAgger-like); rollouts with > 30 deg pitch/roll or > 20 cm height deviation discarded; 100k (single gait) /
  200k (multi-gait) iterations, batch 32, lr 1e-3 (Table I).
- Loss matters: plain behaviour cloning (MSE to MPC inputs) vs MPC-Net Hamiltonian loss, rough-terrain survival
  (s, of 20) at z-scale 4: BC 6.8 +- 4.5 vs MPC-Net 18.9 +- 2.9 vs MPC 19.2 +- 2.6; z-scale 8: BC 2.6 vs 10.6 vs 12.2
  (Table III). Expert-responsibility success with the log-partitioned loss: trot 100 %, static walk 90 % (Table II).
- On hardware an early contact at the end of a trot phase briefly activated the static-walk expert (Fig. 6).
- Inference (marked): (1) mixing teacher and student actions in the rollouts with alpha annealed 1 -> 0 is the same
  idea as the team's BC-in-PPO DAgger and worked for multi-gait students; (2) pure MSE cloning of an MPC teacher was
  clearly less robust than a loss that also carries the teacher's cost-to-go (here the Hamiltonian); the PPO term in
  the team's BC-inside-PPO plays that role; (3) the student had the phase as input — dropping it is untested here.

### S10. Escontrela, Peng et al. 2022, "Adversarial motion priors make good substitutes for complex reward functions" (A1) — FULL (ar5iv 2203.15103)
URL: https://ar5iv.labs.arxiv.org/html/2203.15103
- Style reward (Eq. 3-4): LSGAN discriminator on state TRANSITIONS (s, s'), s = joint angles, joint velocities, base
  linear and angular velocity, end-effector positions; gradient penalty w_gp = 10; r_style = max[0, 1 - 0.25 (D - 1)^2].
  r = 0.35 r_task + 0.65 r_style (Sec. III-F). Task = velocity tracking, commands vx -1..2 m/s.
- Policy obs: joint angles, joint velocities, orientation, previous actions — NO clock, NO reference phase, no
  history mentioned. 30 Hz. 5,280 envs, 4 B steps, 16 h on one V100.
- Data: 4.5 s of German-shepherd mocap (pace, trot, canter, turning), retargeted by IK.
- Gait vs speed: policy switches from pace to CANTER when the command goes 1 -> 2 m/s (Fig. 2, Sec. IV); trot shown at
  1.7 m/s (Fig. 3). Max tested 1.6 m/s in Table II (AMP reaches 1.52). Mechanical CoT AMP 0.93-1.12 vs hand-designed
  reward 1.37-1.54 vs no-style 5.18-14.03 (Table II, sim). Without style reward: foot vibration at high speed (Fig. 5).
- Inference (marked): AMP is the one recipe here that yields a speed-dependent gait switch WITHOUT any clock or phase
  input — the discriminator only judges transitions, the policy chooses which clip-style fits the commanded speed.
  For a bound at 6-7 m/s on our robot we have no mocap; the reference would have to come from our own teacher
  rollouts / TO / a scripted rig (Peng 2020 shows non-physical keyframes are acceptable references). Risks: (a) the
  discriminator sees only short transitions, so it constrains style, not stride timing; (b) mode collapse to the
  easier clip (the earlier multi_amp note was already read by the team); (c) the speed range in the source is
  <= 2 m/s. Cost: a discriminator added to PPO; data = a few seconds of bound states.

### S11. BP2 "Breaking speed scaling in quadrupedal robots via Huygens' coupled-pendulum dynamics" (arXiv 2609.13290) — PART (HTML, first 100k of 110k chars; Tables S1-S4 not visible). The BP2 papers are already read by the team: cite only.
URL: https://arxiv.org/html/2609.13290v1
- Relevant facts only: the 10.74 m/s outdoor gait is a TROT (sagittal model assumes diagonal pairs half a cycle
  apart, Methods); RL policy observes the GAIT PHASE and imitates a kinematic gait generator, then the imitation is
  relaxed (speed-dependent weighting of imitation vs tracking; schedule in Table S4, not visible). This is the
  Jin et al. 2022 IRRL recipe (Nature MI; full text not opened; code repo github.com/WoodenJin/
  High_Speed_Quadrupedal_Locomotion_by_IRRL: README read only, reward code location not visible).
- Inference (marked): the fastest legged robot result in the literature is a trot with a phase input, not a bound.

### S12. Caluwaerts et al. 2023, "Barkour" — PART (ar5iv 2305.14654, distillation sections Sec. IV-B, App. J-K, Tables III-VI)
URL: https://ar5iv.labs.arxiv.org/html/2305.14654
- Three PPO specialists (omni-walk, slope climb, broad jump), no clock, 0.3 s proprioceptive history + heightfield.
  Distilled OFFLINE (BC, L2 loss, no DAgger stated) into one causal Transformer with context 15 steps (~0.3 s):
  17,636 episodes / 10.36 M steps / 57.6 robot-hours of specialist rollouts (Table VI).
- Generalist vs specialists on the course: score 0.73 vs 0.77, 25.8 vs 24.6 s, 0.69 vs 0.74 m/s (Table III).
  MLP student "substantially worse" than the Transformer, longer context helps, 1 % of the data insufficient, 10 % ~
  100 % (Fig. 11, sim ablations). The generalist gives "smooth transitions among different behaviors including
  different gaits", whereas a state-machine switch between specialists "may exhibit jerky motions" (Sec. V/VI).
- Inference (marked): a clock-free student CAN reproduce several teachers' gaits from ~0.3 s of history (15 frames
  at 50 Hz) — our student sees 6 frames = 0.12 s. Their ablation says a longer context helps; we cannot change the
  observation, so the phase must be inferable from 0.12 s, which is ~half a trot stride (245 ms) and ~a third of a
  slower bound stride. Pure offline BC was enough there because skills were slow; for a fast unstable gait the
  team's on-policy DAgger is the safer choice.

### S13. Christmann, Luo, Soeseno, Chen 2023, "Expanding versatility of agile locomotion through policy transitions using latent state representation" (ICRA) — FULL (arXiv HTML 2306.08224)
URL: https://arxiv.org/html/2306.08224
- Separate imitation policies (pace, trot, stand); the reference poses at 4 future steps act as an "implicit phase
  variable" (Sec. IV-A). Transition-net: input = source policy's last-hidden-layer latent + source/destination IDs +
  destination phase; output = success probability; trained with BCE on millions of random switches in sim; switch
  when score > 0.95, queried at 30 Hz (Sec. III-IV). Latent-based accuracy 75-87 % per pair (Table III); +19 % average
  success over the next-best strategy. Dynamic-to-static switches hardest; no bound / gallop tested.
- Inference (marked): a "switch only when safe" gate between a trot policy and a bound policy is published only for
  slow imitation gaits and needs the destination phase as input. Under our one-network contract this would have to
  live INSIDE the exported network (two experts + gate + a phase-free switch rule), which has no published test.

### S14. "Efficient learning of robust quadruped bounding using pretrained neural networks" (Jueying Mini, 22 kg) — FULL (arXiv HTML 2011.00446)
URL: https://arxiv.org/html/2011.00446
- THE CLOSEST PUBLISHED MATCH TO THE TEAM'S SETUP: a 22 kg quadruped, a scripted Raibert-style bounding controller
  (reduced-order model + finite-state machine, Sec. 2.3) as teacher, supervised pre-fit of the network to the
  controller's joint targets (0.01 s ahead), then RL fine-tune. "Clock signal is excluded, so the controller is not
  time-based" (Sec. 2.1): obs 34-d = body height, orientation, body linear velocity, angular velocity, q, qdot.
  Action = joint targets, PD + feedforward, 100 Hz.
- Reward (Sec. 2.4, Table 2, Eq. 2): velocity +160; torque -0.002 (c 0.04); joint velocity -0.0003 (c 0.02);
  GAIT term -50 x sum_i S(t + delta_i) G(i, t), with S(t) = sin wt + (1/3) sin 3wt + (1/5) sin 5wt (a near-square
  wave), G = +1 if foot i in contact else -1, forelegs delta 0, hind legs delta = pi/(2w) (front-hind offset a quarter
  period of w; period ~0.3 s, ~3 Hz per Fig. 3 / 9); left/right position uniformity -0.01, torque uniformity -0.001;
  smoothness -1e-6; pitch limit penalty 20 when |pitch| > 0.3 rad. So the CLOCK IS IN THE REWARD ONLY.
- Pre-fit: SGD 1e-2 then Adam 1e-3, 1e-4, 500 iterations each; MSE 1e4 -> 4e-3 (Table 1, Fig. 6). RL in 160 RaiSim envs.
- Results: without pre-fit the RL policy "stayed in place" (Fig. 7); pre-fit alone fell frequently (Sec. 4.1); pre-fit
  + RL bounded on grass, 4 cm steps, soft ground; the scripted controller itself failed on a 4 cm profile. Speed only
  0.75 m/s peak, 0.32 m/s mean (Sec. 4.2).
- Inference (marked): (1) this directly supports the team's plan shape: scripted bound teacher -> BC -> RL, with any
  clock kept out of the observation; (2) the phase-in-reward-only trick works when every episode starts in a known
  phase (t = 0 at reset) so the policy can stay locked to env time; for a speed-triggered switch mid-episode the
  reward clock would have to be re-zeroed at the switch event (e.g. at the first front-pair touchdown after the
  command crosses the threshold) — untested; (3) speed is 10x below ours.

### S15. Yu et al. 2025, "Discovery of skill switching criteria for learning agile quadruped locomotion" (A1) — FULL (arXiv HTML 2502.06676v1)
URL: https://arxiv.org/html/2502.06676v1
- Five SAC single-skill policies (fall recovery, trot, pace, bound, gallop); periodic skills observe a 2-D PHASE
  VECTOR (sin, cos 2 pi phi) (Sec. 2.1.1); gait specified by a binary reference-contact reward (weight 0.476, the
  largest) with patterns from Owaki & Ishiguro 2017 (Fig. 3); gait weights in Table 2: orientation 0.068, height 0.068,
  velocity 0.170, torque 0.017, joint vel 0.017, body contact 0.048, foot placement 0.034, swing/stance 0.034, yaw
  0.068, ref contact 0.476. Gallop maximises v_x^2, trot / bound track a fixed speed.
- Composition: frozen skills, gating MLP (2 x 256) outputs weights summing to 1; skills composed MULTIPLICATIVELY
  (product of Gaussians, Eq. 2-4), chosen over additive mixture "to avoid blending artifacts". Gate gets no phase.
  Switch thresholds are goal DISTANCES (trot < 2.2 m <= bound < 4.3 m <= gallop), found by CMA-ES (pop 50) wrapped
  around RL; they only shape the reward, the actual switch emerges.
- Real A1: trot -> bound -> gallop transitions demonstrated (no success rates). Manual discrete switching failed on
  bound -> gallop (power-protection shutdown); trot -> bound at a bad phase gave rear knees near the ground / front
  legs lifting high (Fig. 10). Gallop not reliable on hardware (Sec. 5).
- Inference (marked): mixing gaits by a gate works when the experts are frozen and the gate learns WHEN; the failure
  of instantaneous switching at the wrong phase is the main hazard for our "switch above a speed" plan — the BC
  target during the switch should come from a teacher that only changes gait at a chosen event (e.g. front-pair
  touchdown), not from a hard command threshold.

### S16. TOWR (Winkler, Bellicoso, Hutter, Buchli 2018, RA-L 3(3) 1560-1567) — CODE only (towr/src/quadruped_gait_generator.cc); paper PDF not opened (ResearchGate only)
URL: https://github.com/ethz-adrl/towr (file towr/src/quadruped_gait_generator.cc, fetched raw; line numbers not shown by the fetch)
- Initial gait templates in the code (durations in s; TOWR can then optimise phase durations): bound GetStrideBound
  = stand 0.3 / flight 0.1 / stand 0.3 / flight 0.1 (front pair then hind pair, each with a flight in between);
  gallop GetStrideGallop = phases 0.2 / 0.3 / 0.2 / 0.2 / 0.2 / 0.3 / 0.2 / 0.2 with front->hind transitions; pronk
  push 0.3 / flight 0.4 / land 0.3; fly-trot stand 0.4 / flight 0.1. Model = centroidal dynamics + foot positions /
  forces parameterised by phase (paper abstract via search; not read).
- Inference (marked): TOWR gives an open-loop centroidal plan (body + feet + forces), not joint actions, and its
  templates are slow (~1.25 Hz bound); turning it into a teacher needs a whole-body tracking controller (inverse
  dynamics or a phase-conditioned RL tracker as in DTC / Opt-Mimic, S9) — two extra layers before any distillation.
  For our robot a cheaper "TO" is the team's own CMA-ES rig search, but the rig must include the closed-loop
  touchdown-angle / pitch rules of S6-S7 or it will repeat the 0.35 s fall.

### S17. STRIDER (humanoid, arXiv 2609.23483) — PART (distillation Sec. III-B to III-D, Eq. 10-16, Table II). CORRECTION to the 4 Nov report
URL: https://arxiv.org/html/2609.23483
- The earlier report ("Clockfree gaits contact and energy.md", line 15) cites STRIDER as an example of distilling a
  clock-conditioned teacher into a CLOCK-FREE student. On reading: the student KEEPS the phase inputs (Sec. III-D,
  Eq. 12); nothing is removed; no history ablation. That citation is wrong.
- Useful anyway: multi-expert -> one student, teacher chosen per step by a state machine, loss
  L = (1 - alpha) L_PPO + alpha (L_rec + beta L_align) (Eq. 16) — the same structure as the team's BC-in-PPO; removing
  the DAgger term left the reward on a lower plateau, removing PPO raised foothold error 113 -> 160 mm (Table II).
  6-frame history at 50 Hz (Sec. III-B2), same as ours.

### S18. Shao et al. 2022, "Learning free gait transition for quadruped robots via phase-guided controller" (Black Panther, 9 kg) — FULL (ar5iv 2201.00206). Reward already in the 7 Nov report; only the transition mechanism here
URL: https://ar5iv.labs.arxiv.org/html/2201.00206
- Four per-leg phases from coupled Hopf oscillators (Eq. 2-4; alpha 50, mu 1, b 50, delta 1) or hand-written
  periodic functions; gait = phase-offset vector (Table I): bound [0, 0, pi, pi], T 0.3 s, duty 0.4; trot [0, pi, pi,
  0], T 0.5 s, duty 0.5. Policy OBSERVES sin/cos of all four phases (8 of 41 inputs, Sec. III-D).
- Transition = swap the oscillator coupling matrix (Eq. 4); offsets move with overshoot k = 0.5 (Eq. 5); pace -> trot
  took ~1.5 s (Fig. 4); trot -> bound on hardware at 0.5 m/s took ~1.3 s, similarity 0.83, velocity error 0.21 m/s.
  Sim bound similarity 0.87, velocity error 0.16 m/s (Table III); "bounding shows a larger pitch angle" (no number).
  Joint-imitation reward (weight 0.5) to a polynomial swing (8 cm height) + reference state initialisation.
- Inference (marked): the transition is smooth only because the oscillators move the phase offset continuously over
  ~1.3-1.5 s (4-5 strides). A teacher for us could copy that: during the switch, shift the hind-pair timing relative to
  the front pair gradually (trot offset 0.5 between diagonals -> bound 0 within pairs) instead of jumping.

### Not opened / not read (no conclusions drawn from these)
- Di Carlo et al. 2018 convex MPC (dspace.mit.edu PDF): HTTP 429 twice. FAIL.
- Raibert 1990 bounding (J. Biomech.): not searched to full text. FAIL.
- Talebi et al. / Poulakakis-Smith-Buehler 2005 Scout II controller papers: ResearchGate 403. FAIL.
- Jin et al. 2022 IRRL (Nature MI): full text not opened; GitHub README only.
- Winkler 2018 TOWR paper body: not opened (code file only).
- Shafiee et al. supplementary (reward weights): not available in the ar5iv render.
- AcL (arXiv 2503.21401, teacher policies used as style rewards for a student) and Cooke & Fisher 2025 (reference-free
  gaits): seen only as search snippets; not read.

### S9. Jenelten et al. 2024, "DTC: Deep Tracking Control" (ANYmal, Science Robotics) — FULL (arXiv HTML 2309.15462, Methods + Results + Table 2-3 + Supp. Table 1)
URL: https://arxiv.org/html/2309.15462
- TO (TAMOLS) re-solved at each touchdown (and after pushes/falls) inside training, CPU-side; RL policy tracks it.
  Policy observes footholds (8), joint positions at touchdown (12), DESIRED CONTACT STATE (4) and TIME LEFT IN PHASE (4)
  — i.e. a phase input — plus reference twist; the base trajectory goes only to the critic (Table 2).
- Rewards (Eq. 1-3, Table 3): base tracking exp(-sigma ||b* - b||^2) for position (sigma 1200), rotation (90), lin. vel.
  (10), ang. vel. (1), lin. acc. (0.05), ang. acc. (0.005), each weight 1; foothold -ln(||p* - p||^2 + 1e-5), weight
  6, paid once per cycle at intended contact with force > 1; consistency weight 20; foot power -0.02, joint power
  -0.025, action rate -0.02, joint acc -1e-6.
- Only a fixed trot (stride 0.93 s, swing 0.465 s); "letting the policy suggest a contact schedule" is future work.
- Cost: 4096 envs, 90,000 epochs (usable after ~6,000 = 1 day; converged after 2 weeks); throughput 1.7x lower than
  plain RL because of the online optimiser.
- Inference (marked): the "TO in the loop + RL tracker" recipe is proven only for trot at walking speeds with phase
  inputs; for us it could at most produce a privileged bound TEACHER (with phase), which then still needs distillation
  to the clock-free student; the compute cost (online TO) is large for our budget.

