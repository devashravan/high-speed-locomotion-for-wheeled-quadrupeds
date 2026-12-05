# B. PD gain / actuator randomisation and actuator models (back-EMF, voltage limit, friction)

Notes 5 Dec 2026. Builds on `qdd_sim2real_literature.md` Sec. 1-2, 4 (already covered: BP2 dq-model + voltage circle +
saturation ablation, Wensing regimes, Nesler AK80-9, moteus saturation, Go2 thermal, Isaac Lab DCMotor, Go2-W, AK80-9
friction, wheeled ANYmal wheel-drive net, Walk These Ways actuator net, Rapid Locomotion motor strength 90-110 %).
Not repeated. "INFERENCE" = mine.

## PD-gain randomisation ranges found (per paper)
| Source | Nominal gains | Randomised range | Sampling |
|---|---|---|---|
| Li et al. 2024 Cassie, arXiv 2401.16889 Sec. VI-E Table IV | robot PD 2 kHz | x[0.7, 1.3] independently per joint | per episode |
| Imai et al. 2022 MMDR, arXiv 2109.14549v2 Table III | Kp 40 / Kd 0.6 (A1 hardware) | Kp 40-90, Kd 0.4-0.8 (asymmetric, mostly stiffer) | per episode |
| xTerra mjlab SVAN M2 (from earlier report) | - | x0.8-1.2 | - |
| Campanaro 2022 ERFI (arXiv 2209.12878v2) | A1 Kp 15 / Kd 1; ANYmal C 80 / 2 | no gain DR; per-step joint torque noise up to 40 N m instead; A1 hardware still walked with knee Kp at 1/3 | per step + per episode |

| Miller et al. 2025 Spot, arXiv 2504.17857v3 Sec. III-D | Kp 60 / Kd 1.5 | none (only 8 params system-identified) | - |
| MPC-Injection Go2, arXiv 2606.26392 (search snippet only) | hip/thigh 20/1, calf 40/2 | Kp, Kd x[0.9, 1.1] | - |
| Compliant-feet quadruped, arXiv 2605.14411 (search snippet only) | Kp 80 / Kd 2.5 | Kp x[0.8, 1.3] | - |

- Xie et al. 2021 (team-read, cited only, arXiv 2011.02404): policies trained with kp 160 failed on Laikago with or
  without DR; kp 40 / kd 0.5 transferred even without DR; "unnecessary randomization ... conservative policies";
  recommends finding the high-sensitivity parameters in sim and randomising only those (search snippet of abstract /
  Sec. on Table III). Relevant to weakness 3: STIFFER-than-nominal PD is the documented failure direction.

## Sources

### Hound (KAIST), arXiv 2312.17507 (team-read paper; cited only for the back-EMF / over-speed point)
URL: https://arxiv.org/html/2312.17507
- Motor operating region (MOR): -V_bus <= (R/Kt)*tau + (1/Kv)*omega <= V_bus (Sec. II-A, Eq. 2); torque that
  violates it is "saturated to the boundary of MOR" (Sec. II-C, II-E1). Quadrants 2 and 4 (regenerative) are wider
  "because back EMF can add to the battery voltage" (Sec. II-A). Battery charged to 81 V of 84 V max to leave room for
  reverse current (Sec. III-B).
- Hardware: 6.5 m/s with MOR vs 4.5 m/s without (Table II); no-MOR policy fell at 5 m/s (Fig. 9). Kp 50 / Kd 1,
  policy 100 Hz.
- INFERENCE (from Eq. 2, not stated in the paper): when omega/Kv > V_bus (above no-load speed in the direction of
  motion) the upper bound on tau becomes NEGATIVE, so the clipped torque is a braking torque, not zero. This is exactly
  the team's weakness 4: a sim that clips to zero at and above no-load speed over-estimates the real motor, which would
  produce back-EMF braking of magnitude roughly Kt*(Ke*omega - V_bus)/R (if the drive's FETs conduct / the drive
  applies zero voltage the braking is Kt*Ke*omega/R, i.e. a short-circuit brake). Which happens depends on the drive's
  behaviour (current-controlled FOC will try to hold commanded current but cannot reverse the sign of the available
  voltage). Recipe: clip tau_pd to [tau_min(omega), tau_max(omega)] with tau_max = Kt/R*(V_bus - Ke*omega) and
  tau_min = Kt/R*(-V_bus - Ke*omega) (each also clipped by +-tau_peak); this gives braking above no-load automatically.
  Slope Kt*Ke/R can be read from the team's dyno curve as plateau-to-zero slope (38.7 N m over the linear drop to 24.3
  rad/s) - must be checked against how the dyno curve was fitted.

### Miller, Yu, Brauckmann, Farshidian (RAI Institute) 2025, "High-performance RL on Spot: optimizing simulation parameters with distributional measures", arXiv 2504.17857v3
URL: https://arxiv.org/html/2504.17857v3
- Kp 60 / Kd 1.5 all 12 joints, policy 50 Hz, torque at 200 Hz; measured gRPC latency modelled as a 5 ms action buffer
  (Sec. III-A, III-D, Fig. 2).
- Only 8 sim parameters tuned by CMA-ES (100 iterations, population 10) to minimise Wasserstein / MMD between real and
  sim distributions of joint position, joint velocity and action over 4 scripted command sequences x 5 hardware runs
  (Sec. III-B/C). Table I (initial -> optimised): hip friction 0 -> 0.008 N m, knee friction 0 -> 0.180 N m, torque
  limit +-70 -> +97 / -108.79 N m, speed limit +-20 -> +25.03 / -22.22 rad/s, torque-speed intersect 0 -> 9.48 / -8.32
  rad/s. Knee torque limit = min(position-dependent limit, optimised torque-speed line) (Sec. III-A).
- Hardware max speed 3.8 -> 5.2 m/s after ONE optimisation iteration; flight-phase gaits that previously failed on
  hardware then worked (Sec. IV-A).
- Pre-optimisation hardware symptoms: lower torque than expected, SLOWER SWING recirculation, joint position
  overshoot; both policies "struggled to produce negative torque during swing", attributed to unmodelled power
  distribution limits (Sec. III-B, IV-B, Fig. 6). Knees "required the most modelling" (Sec. IV-B).
- No joint friction / damping / torque-limit DR during training; no per-parameter ablation (cannot say which mattered
  most).
- INFERENCE for DHAV-Hy: closest published analogue to the team's knee-overspeed-in-swing issue: on Spot the swing
  (knee, high speed) was where sim and real diverged most, and an asymmetric torque-speed envelope per direction was
  what fixed it. Without hardware data the team cannot fit such a line, but it can randomise the envelope's speed
  intercept and slope (e.g. no-load speed x0.85-1.0, plus braking beyond no-load) per episode.

### Bjelonic, Tischhauser, Hutter 2025, "Towards bridging the gap: systematic sim-to-real transfer for diverse legged robots", arXiv 2509.06342
URL: https://arxiv.org/html/2509.06342 (read 0-194k in two windows)
- Identified per joint: armature, viscous damping, Coulomb friction, joint bias; plus ONE global delay Td (Eq. 2),
  ~4n+1 params, by CMA-ES on joint-position MSE from ~20 s of in-air data (Sec. 2.2, 3.1.2). Torque / velocity
  saturation applied deterministically, PD gains and Kt taken as known.
- Identified delay Td: 7.5 ms on ANYmal D and Tytan, 0 ms on "Minimal" (Table 6, Sec. 4).
- ANYmal walking: URDF-only policy failed (crane); actuator network and the identified model both worked, ~0.85 m/s
  steady; actuator net showed more variance and ~5 deg joint position bias in air (Sec. 4.1.2, 4.2.2, Fig. 1).
- Authors claim the identified model "removes the need for dynamics randomization" for blind quadruped locomotion in
  their setting (Sec. 5-6). Speeds tested only ~1 m/s - no high-speed evidence.
- Appendix A: voltage-limited current bandwidth: L di_q/dt <= U_max - R i_q - e_q (back-EMF e_q), f ~ R/(2 pi L)
  ~310 Hz at 48 V (Eq. 30-33). Power model with regeneration coefficient k_regen 0.3 (Tytan, Minimal) / 0.0 (ANYmal)
  (Eq. 11-14, Table 2).
- INFERENCE for DHAV-Hy: a 7.5 ms identified delay on ANYmal with joint-level PD is in the same range as the team's
  6 ms base delay; the team cannot identify anything without hardware, so DR remains the only route.
