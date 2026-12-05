# F. High-speed legged / wheeled-legged sim-to-real reports: what they modelled

Notes 5 Dec 2026. Already in `qdd_sim2real_literature.md`: BP2 (dq motor model, 13.2 m/s treadmill / 11.65 outdoors),
Rapid Locomotion speed gap (5.46 sim vs 3.81 real), wheeled ANYmal Lee 2024 (5.0 of 6.3 m/s, actuator net +
wheel-drive net), Go2-W, Hound (team-read). Not repeated. "INFERENCE" = mine.

## Sources

### Margolis et al. 2022/2024, Rapid Locomotion via RL (Mini Cheetah), ar5iv 2205.02824 (re-read for modelling details)
URL: https://ar5iv.labs.arxiv.org/html/2205.02824
- DR (Table I): friction 0.05-4.0, restitution 0-1, payload -1..3 kg, CoM +-0.10 m, motor strength 90-110 %. NO
  latency, PD-gain or IMU randomisation; Kp 20 / Kd 0.5 fixed, untuned (Sec. III-A/B).
- Teacher-student "online system ID" from 15-step history of joint angles + IMU (Sec. III-B/C): real speed at a 6.0
  command 3.81 m/s with it vs 2.49 m/s without (Table IV).
- Commands: grid adaptive curriculum 0.5 m/s x 0.5 rad/s cells starting [-1,1]; uniform sampling over [-4,4] x [-5,5]
  failed to learn (Sec. III-D). Hardware: operator remote; "we ramped the velocity command to 6.0 m/s" (Sec. IV-B).
- Hardware observations: body sinks and leans at speed (-> height / orientation penalties); feet slip on ice; residual
  gap attributed to over-estimated motor strength or friction and "aspects ... probably not captured under any
  configuration of the simulator" (Sec. IV-B).

### Miller et al. 2025 Spot 5.2 m/s (RAI), arXiv 2504.17857v3 -> see B file
- What had to be modelled: per-direction joint speed limit and torque limit with a torque-speed line per joint (knee
  also position-dependent), joint (knee) friction, 5 ms action latency, state-estimator-derived observation noise.
  Fitted from 20 hardware runs by CMA-ES on distribution distances. 3.8 -> 5.2 m/s on hardware, flight trot enabled.
- Hardware symptom before fit: swing too slow, could not produce negative torque in swing (Sec. IV-B).

### HACL "History-aware curriculum learning for fast locomotion" (Go1), arXiv 2505.18429
URL: https://arxiv.org/html/2505.18429
- Sim 6.7 +- 0.2 m/s at a 7 m/s command; hardware Go1 4.1 +- 0.2 m/s on carpet; yaw 3.7 rad/s (Sec. V-A/B, Table II).
- DR "follows prior work with minor tweaking" (joint friction, motor delays, sensor noise; no table). WIDER DR cut
  sim speed to 5.3 m/s vs 5.45 m/s at a 6 m/s command, so they reverted (Sec. IV-A).
- Hardware failure modes: lateral drift on 2-8 m runs, slips / micro-bumps on low friction, trot-to-crawl dropouts
  0.5-1.0 s; gap attributed to actuator/sensor latency, terrain outside DR, state-estimation delay, joint heat-up
  (Sec. V-E). Speed ratio real/sim ~0.61 (INFERENCE: 4.1/6.7).

### Bjelonic et al. 2025 (ETH), arXiv 2509.06342 -> see B file: identified 7.5 ms global delay + per-joint armature,
damping, Coulomb friction, bias replaced DR for ~1 m/s blind walking; no high-speed data.

### Hound (KAIST) arXiv 2312.17507 -> see B file: voltage-based motor operating region was the difference between
6.5 and 4.5 m/s on hardware (Table II).
