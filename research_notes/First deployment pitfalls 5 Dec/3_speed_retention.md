# 3. Speed retention: sim speed vs real speed for fast RL policies

Every number has a URL. Own reasoning marked INFERENCE.

## Summary table (filled as read)

| Work | Robot | Sim | Real | Retention | What closed the gap |
|---|---|---|---|---|---|
| Rapid Loco w/ adaptation | Mini Cheetah | 5.46 | 3.81 | 70 % | history-based online sysid |
| Rapid Loco DR-only | Mini Cheetah | 5.07 | 2.49 | 49 % | - |
| HACL | Go1 | 6.7 | 4.1 | 61 % | (DR only, latency not modelled) |
| KAIST Hound w/ motor operating region | 45 kg | 6.5 | 6.5 treadmill / 5.9 outdoor track | ~100 % / 91 % | torque-speed envelope in training |
| KAIST Hound w/o MOR | 45 kg | 6.5 | 4.5 (fell at 5) | ~69 % | - |
| BP2 refined actuator model + ACS | 36.5 kg | 12.4 (MuJoCo sim2sim) | 11.65 outdoor / 13.2 treadmill | 94 % / 106 % | torque-speed + d-axis voltage envelope |
| Spot RL kit untuned -> tuned | Spot | n/a | 3.7 -> 5.2 | n/a | CMA-ES fit of friction + torque-speed envelope + 5 ms delay |
| Wheeled ANYmal | ANYmal-C wheels | n/a | 5.0 (79 % of 6.3 wheel ceiling) | n/a | actuator net + learned wheel current model |

## Data points

### KAIST Hound, Actuator-Constrained RL https://arxiv.org/html/2312.17507
- "both policies can achieve 6.5 m/s in simulation". Real treadmill: WITH motor operating region (MOR) constraint 6.5 m/s; WITHOUT 4.5 m/s (Table II), and no-MOR "fell at 5 m/s" in the sim-to-real reward-gap analysis. MOR policy's sim-to-real reward gap did not grow after 3.5 m/s; no-MOR gap kept rising with speed.
- Training command range grew to U(-1.4, 7.0) m/s; deployed max 6.5 m/s (at 7 m/s cmd the robot was pushed off the treadmill). So trained ~0.5 m/s (8 %) above the best deployed speed.
- Deployment procedure: treadmill in 0.5 m/s steps; outdoor 5.9 m/s (softer urethane track) with "the same command" that gave 6.5 on the treadmill.
- Battery charged to 81 V of 84 V max (margin).
- Gait reward spreads torque across legs to avoid single-motor saturation bottleneck.

### BP2, Extending the Speed Limit ... Refined Actuator Modeling and Adaptive Command Scheduling https://arxiv.org/html/2609.13289
- 36.5 kg, 60 V bus. MuJoCo sim2sim max: refined model 12.4; square envelope 11.0; simplified DC (no d-axis voltage) 11.7; baseline 9.4. Hardware outdoor 11.65, treadmill 13.2.
- Ignoring torque-speed limits -> policy exploits unrealisable envelope; saturation on hardware -> "power deficits, oscillatory dynamics, and amplified pitch oscillations near terminal velocity". Hind hip motors near limits.
- Adaptive command scheduling: new command bounded to window (dv = 1 m/s) around current body velocity.
- No direct test of over-commanding.

### Thermal (secondary, from search) 
- BP2 sibling paper: rear hip motor heats ~1.8 C/s at >10 m/s: https://www.alphaxiv.org/abs/2609.13290 (search snippet)
- Go2 shuts down at ~86 C motor temperature: https://arxiv.org/pdf/2611.22231v1 (search snippet)
- INFERENCE: first-run sprints are short, heat matters for repeated trials, not for one dash.

| Work | Robot | Command | Sim speed | Real speed | Retention | Source |
|---|---|---|---|---|---|---|
| Rapid Locomotion (Margolis 2022), with online sysid (teacher-student) | Mini Cheetah | 6.0 | 5.46 | 3.81 +- 0.09 (3 seeds), best 3.9 | ~70 % | https://arxiv.org/html/2205.02824v1 (Table IV) |
| same, DR only (no sysid / adaptation) | Mini Cheetah | 6.0 | 5.07 | 2.49 +- 0.07 | ~49 % | same |
| HACL (2025) | Go1 | 7 | 6.7 +- 0.2 | 4.1 +- 0.2 (carpet, 90 % success) | ~61 % | https://arxiv.org/html/2505.18429 |

### Rapid Locomotion details (https://arxiv.org/html/2205.02824v1)
- DR: friction 0.05-4.0, restitution 0-1, payload -1..3 kg, COM +-0.10 m, motor strength 90-110 %. Latency NOT randomised. PD kp 20 kd 0.5 (chosen low for smoothness), max torque 17 Nm.
- Student estimates 8-d latent from 15-step history.
- Authors' explanation of remaining gap: simulator may overestimate motor strength or ground friction -> "suboptimal real-world top speed".
- Outdoors grass 3.4 m/s (abstract / https://agility.csail.mit.edu/).
- Rough-terrain training reduces flat top speed (figure only).
- INFERENCE: the adaptation (history -> latent) was worth ~1.3 m/s on hardware (2.49 -> 3.81) while costing nothing in sim (5.07 vs 5.46). Sim-only scores do not reveal how much hardware speed a robustness feature buys.

### HACL details (https://arxiv.org/html/2505.18429)
- DR on joint friction, motor delays, sensor noise (ranges not given). Over-randomisation cut sim speed 5.45 -> 5.3 at 6 m/s cmd.
- Gap 6.7 sim -> 4.1 real (~39 % lower). Authors' causes: actuator/sensor latency, terrain outside DR, state-estimation delay causing conservative outputs, joint heating. Not tested at very high speeds "given hardware safety issues and lab limitations".
- Real terrain peaks: tile 3.1, cement 3.3, grass 1.8, pebbles 2.1 m/s. Failure modes: lateral drift on straight runs, slips, trot-to-crawl transitions 0.5-1.0 s.
- INFERENCE: the real number is partly "how fast the operator dared to command" - first runs are usually ramped conservatively.

### Spot RL Researcher Kit (RAI Institute, ICRA 2025) https://arxiv.org/html/2504.17857v1
- Baseline policy (no tuned sim params): diverged from sim on hardware, sustained max 3.7 m/s. After tuning 8 sim params with CMA-ES on distribution distances (Wasserstein / MMD) between hardware and sim joint pos/vel/action data: 5.2 m/s on hardware. Default Spot controller 1.6 m/s.
- The 8 tuned params were: joint friction (hip 0.008 Nm, knee 0.180 Nm), torque limits (+97 / -108.79 Nm), speed limits (+25.03 / -22.22 rad/s), torque-speed intersect (9.48 / -8.32 rad/s). I.e. the TORQUE-SPEED ENVELOPE + friction. Delay: measured gRPC round trip, simulated by buffering actions 5 ms.
- Pre-tuning hardware symptoms: lower measured torque than expected, slower swing-leg recirculation, joint position overshoot. Flight-phase gaits "previously failed on hardware" and worked after tuning.
- Remaining unmodelled: power distribution limits -> both policies struggled to produce negative torque during swing recirculation.
- "a single iteration of the algorithm sufficient to markedly improve performance."
- Sim top speed not reported.
- Blog: speed 1.7 -> 5.2 m/s; method = randomise masses, motor torque constants, friction + make robot model more accurate via focused testing: https://rai-inst.com/resources/blog/rai-institute-2025-a-year-of-innovation-for-robotics-and-ai/
- INFERENCE: for a fast gait, the swing leg recirculation is limited by the torque-speed envelope at high joint velocity; a sim that is too generous there produces a gait whose swing cannot be reproduced. Matches our own memory note "knees limit the SWING, not the push".

### Wheeled ANYmal (Lee et al., Science Robotics 2024) and Swiss-Mile
- Search summary (to verify in paper): peak 5.0 m/s on flat; hardware limit 6.3 m/s = 45 rad/s x 0.14 m wheel radius. Swiss-Mile press claim 6.2 m/s (2021) is a press statement. https://junja94.github.io/learning_robust_autonomous_navigation_and_locomotion_for_wheeled_legged_robots/assets/paper/AOW_preprint.pdf
- Swiss-Mile / B2-W: 6 m/s top, 2 m/s operating speed: https://www.uncrewed-systems.com/swiss-mile-ugv/
- VERIFIED in arXiv HTML https://arxiv.org/html/2405.01792 : "peak speed of 5.0 m/s on flat terrain"; hardware limit 6.3 m/s (45 rad/s x 0.14 m) -> ~79 % of the wheel-speed ceiling. Low-level training vx range [-2.5, 2.5] m/s (the peak-speed run's training range is not stated in what I read).
- Wheel model: "Wheel actuators are pseudo-direct drives and we do not have access to accurate torque measurements" -> learned mapping (velocity command + past velocity readings -> motor current), tau = K_tau * GR * I, plus Coulomb/stick friction with randomised constants. Joints: actuator network (SEA).
- INFERENCE: ETH treated the WHEEL VELOCITY LOOP as something to be learned from data, not as an ideal velocity source. For us (hub motors, velocity targets) the wheel loop's torque saturation and back-EMF at 30+ rad/s is the analogue.
