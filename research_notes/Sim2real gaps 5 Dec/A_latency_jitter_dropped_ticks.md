# A. Time-varying latency, jitter, dropped / missed control ticks

Notes 5 Dec 2026. Builds on `research_notes/DHAV Hy hardware and sim2real/qdd_sim2real_literature.md` Sec. 3 (already
covers: Asimov U[0,25] ms action delay + per-episode IMU delays, Go1 constant 20 ms, Go2-W 3-8 sim steps, Isaac Lab
DelayedPDActuator per-env integer delay, Mini Pupper 76 ms + LSTM, Laikago <4 ms, ODRI WiFi 4 % packet loss, HiLo
filtered targets). Not repeated here.
Reading method: WebFetch summariser over the arXiv HTML in 100k-char windows unless stated. "INFERENCE" = mine.

## Synthesis (read the sources below for support)
- Published delay models, by type: per-episode constant (Cassie 0-25 ms, MMDR 0-40 ms, Asimov 0-25 ms, Isaac Lab);
  piecewise-constant redrawn every 1 s (humanoid delay-margin paper, 0-50 ms); per-step Bernoulli stale observation
  (Ascento, p = 0.5 ~ 20 ms); per-step hold-previous-action k ~ U{0..decimation} (MDPI wheel-legged, snippet);
  per-step random joint torque (RFI) as an implicit timing perturbation. No paper found that models a drifting
  delay with ~100 ms dwell at high speed, or a held-target missed tick, or evaluates either on hardware.
- Measured latencies: A1 joint/IMU/actuation 2.5 +- 1 ms each; Booster 9-12 ms round trip; ANYmal / Tytan
  identified 7.5 ms; Spot 5 ms buffer; (earlier notes: Go1 ~20 ms, Asimov ~13 ms median). No published latency
  DISTRIBUTION over time (drift) for a legged robot was found; the only real distribution used in training was a WiFi
  dataset (DCAC) and xTerra's group's 5 ms-bin histogram (earlier report).
- Evidence on history vs delay: MMDR found history without delay DR worse on hardware; theory (DCAC, Chen 2022) says
  random delays need history (or the delay value); LSTM > MLP under long delay (Mini Pupper, Visual CPG-RL, snippets).
- Evidence on cost: delay DR widened the delay margin 20-30 -> 50-70 ms but on the most dynamic motion cut
  payload / push robustness (humanoid delay-margin paper, Table 4). This is the only paper found that reports the
  same kind of regression the team saw.

## Sources

### Li et al. 2024, Cassie "RL for versatile, dynamic, robust bipedal locomotion control" (IJRR), arXiv 2401.16889
URL: https://arxiv.org/html/2401.16889 (read chars 0-300k of 344k; appendices A, C-E not reached)
- Policy 33 Hz, joint PD at 2 kHz on the robot (Sec. V).
- Communication delay modelled as a zero-order hold between the policy computer and the real-time computer that
  "affects the timing of sending actions and receiving observations"; range [0, 0.025] s (Sec. VI-E, Table IV).
  The text says delay matters most for jumping and running (abstract / Sec. VI). Per-step vs per-episode for delay is
  not stated explicitly; dynamics parameters "at each episode ... are sampled" (Sec. VI-E).
- Same Table IV: motor PD gains x[0.7, 1.3] sampled independently per joint; joint damping [0.3, 4.0]; link mass
  x[0.5, 1.5]; friction [0.3, 3.0]; noise modelled as Gaussian whose MEAN is sampled per episode (i.e. a bias):
  motor pos [-0.002, 0.002] rad, vel [-0.01, 0.01] rad/s, gyro rotation [-0.002, 0.002] rad, lin-vel estimate
  [-0.04, 0.04] m/s (Sec. VI-E, Table IV).
- Dual history: 4-step short + 66-step (~2 s) long I/O history; long-only does not beat short-only; dual is best
  (Sec. V, VII-B, Fig. 6; numbers only in figures). No delay-specific ablation found in the parts read.
- Three-stage curriculum: single task -> task (command) randomisation -> dynamics randomisation (Sec. VI-A); no
  forgetting analysis between stages.
- Running: 100 m in 27.06 s, peak estimated 4.2 m/s; estimator has "nontrivial" error at high speed (Sec. VIII / X).
- Evidence strength: strong hardware paper, but delay range is per-episode-style; it does not test drifting delay.

### Campanaro et al. 2022, RFI / ERFI "Learning and deploying robust locomotion policies with minimal dynamics randomization", arXiv 2209.12878v2
URL: https://arxiv.org/html/2209.12878v2
- RFI: uniform random joint torque tau_r ~ U(-lim, lim) added to the PD torque, RESAMPLED EVERY IMPEDANCE UPDATE
  (Eq. 6); RAO: a per-episode constant torque offset (Eq. 7); ERFI-50 = half the envs RFI, half RAO (Sec. IV).
- Sec. V-A "How does RFI model delays?": on a 0.17 rad knee step (Kp 15, Kd 1) RFI makes rise and settling times
  random (faster or slower depending on sign); authors claim RFI implicitly randomises delay / friction / inertia
  (Fig. 2a). The delay evidence itself is only on their website, not in the paper; no latency sweep in the paper.
- Limits tested: (20,20), (30,30), (40,40) N m for (RAO, RFI) on ANYmal C; (40,40) most robust (Fig. 5i, Sec. VIII).
- Base force injection > 5 N / torque > 3 N m on ANYmal C produced pronking, so only joints were perturbed (Sec. IV).
- RAO / ERFI-50 ~53 % higher stair success than RFI under mass variation (Sec. VIII). A1 hardware: knee Kp cut to
  1/3 of nominal still walked (Fig. 4, qualitative).
- INFERENCE for DHAV-Hy: per-step torque noise is a cheap, generic way to make the policy tolerant of "the joint
  arrived early/late" without modelling delay explicitly; it is the closest published recipe to "timing that varies
  within an episode". No source shows it fixes drifting delay specifically.

### Imai et al. 2022, MMDR "Vision-guided quadrupedal locomotion in the wild with multi-modal delay randomization" (IROS), arXiv 2109.14549v2
URL: https://arxiv.org/html/2109.14549v2
- Measured A1 latency (Tables I-II): joint state / IMU / actuation 2.5 +- 1 ms each; state-only inference
  0.004 +- 0.026 s; state+vision inference 40 +- 9 ms.
- Proprioceptive delay sampled once PER EPISODE in 0-40 ms, delayed observation linearly interpolated from a 400 Hz
  buffer (Sec. IV-C, Table III); evaluated at 40-120 ms. No action-delay model.
- Kp 40 / Kd 0.6 on hardware, randomised Kp 40-90, Kd 0.4-0.8 in sim (Table III); policy 25 Hz, PD 400 Hz.
- Fixed-delay training was worse than randomised delay in sim (static obstacles distance 18.5 vs 28.7; Fig. 7).
- Frame stacking without delay randomisation did worse on hardware than MMDR (Table V) -> history alone did not
  replace delay randomisation in this paper.

### "Delay randomization widens the delay margin of learned humanoid motion trackers", arXiv 2610.32277v1
URL: https://arxiv.org/html/2610.32277v1 (simulation-only study)
- Training delay: integer lag L ~ U{0..10} physics steps (0-50 ms at 5 ms), REDRAWN EVERY 1 s (200 steps) with a
  per-robot phase -> piecewise-constant, i.e. a "drifting" delay much like the team's drift cells (Sec. 3).
  Policy 50 Hz, PD 200 Hz. Only previous action in the observation, no history; delay not given to the policy.
- Delay margin (largest constant delay with >= 50 % survival): 20-30 ms without delay DR; 50-70 ms with it (14/15
  policies exceed the 50 ms training max). Survival at 40 ms: 95 % vs 15 % (Sec. 4.2-4.3, Table 3).
- Cost: nominal tracking error +0.02-0.06 rad on 4 of 5 motions; on the most dynamic motion (studio dance) the
  delay-randomised policy LOST robustness to other perturbations: 2 kg payload 98 -> 82 % survival, 3x pushes 10 -> 3 %,
  no base-velocity obs 37 -> 5 % (Table 4, Sec. 4.4). Friction 0.15 on tennis improved 23 -> 48 %.
- Time-varying / jittery delay and dropped commands NOT evaluated (eval used constant delay).
- Their recommendation: measure command latency, randomise over a range that covers it with margin, report the
  delay margin (Sec. 5).
- INFERENCE for DHAV-Hy: this is direct published evidence for the team's experience that adding delay DR to the
  most dynamic behaviour can cost robustness elsewhere (push / payload). Their delay was already piecewise-constant
  every 1 s, slower than the team's 100 ms drift.

### Chamorro et al. 2024, "RL for blind stair climbing with legged and wheeled-legged robots" (Ascento hardware), arXiv 2402.06143
URL: https://arxiv.org/html/2402.06143
- Delay model = PER-STEP STALE OBSERVATION: with probability 50 % the policy acts on the previous step's state, which
  "simulates a 20 ms delay" (Sec. III-C). This is a per-step Bernoulli (jitter-type) model, not per-episode.
- Hardware: without delay randomisation Ascento's joints oscillated up to ~15 rad/s; with it peak joint velocity
  stayed < 1.5 rad/s (Sec. IV-C).
- Noise (actor only): ang vel +-20 %, projected gravity +-5 %, joint pos +-1 %, joint vel +-150 % (Table I).
- Wheels: velocity targets, no tyre model; slippage from kick-back and tyre-profile irregularity (Sec. IV-B).
- INFERENCE for DHAV-Hy: the closest published analogue to the team's "missed tick" is this stale-observation
  Bernoulli model (missed obs) and the "hold previous action for k sim steps" per-step model of the MDPI wheel-legged
  paper (snippet only, could not open). Neither publishes a held-target 40 ms model or a drift model at high speed.

### Bouteiller, Ramstedt et al. 2021, "Reinforcement learning with random delays" (ICLR), arXiv 2010.02966
URL: https://arxiv.org/html/2010.02966 (read 0-100k of 103k)
- Random-delay MDP: augmented state = delayed observation + buffer of last K actions + observation delay omega +
  action delay alpha (Sec. 2.1, Def. 1). Delays can be dropped from the state only if constant ("they don't carry
  information"); for RANDOM delays the paper says it is "possible to do much better" with the delays in the state.
  Delays measured by timestamps (App. A.2).
- Experiments: WiFi delay dataset discretised at 20 ms (histogram cropped 60 ms, outliers ~1 s), uniform random
  omega in [0,2], alpha in [1,3] steps (Sec. 5, App. D.3). SAC without augmentation was near-random even with a 1-step
  constant delay (Fig. 9). Results figure-only (no numbers extracted).
- INFERENCE for DHAV-Hy: theory says a policy facing time-varying delay needs either the delay value or enough
  action history to infer it. The team's 6-frame history includes past actions (if it does), but cannot be given a
  measured delay because the deploy interface is fixed. So the delay must be inferred from history; this argues for
  (a) the last actions being in the history and (b) training drift with dwell times the history can resolve.

### Search-snippet-only (not opened)
- Visual CPG-RL, arXiv 2212.14400v2: LSTM / CPG policies more robust than MLP to 90 ms sensory delays (snippet).
- CALF, arXiv 2603.12543: latency ~ N(30 ms, 10 ms^2); constant 50 ms training gave partial robustness, "stochastic
  jitter and packet loss are the dominant degraders" (snippet).
- MDPI Machines 14(5):568 (wheel-legged quadruped, contrastive history): per control step, delay k ~ U{0..4} sim steps
  (decimation 4), previous action held for k steps then switched (snippet; HTTP 403 on fetch).

### Booster Gym (humanoid), arXiv 2506.15132
URL: https://arxiv.org/html/2506.15132
- Measured round trip (Python SDK, onboard CPU, joint command -> joint position feedback): 9-12 ms; inference < 1 ms
  (Sec. IV-C, Fig. 8). Trained with sensor-to-actuator latency randomisation 0-20 ms (sampling scheme not stated).
- No DR range table published; cites Chebotar et al. for "excessive randomization may lead to overly conservative
  policies" (Sec. II-A) without own evidence.
