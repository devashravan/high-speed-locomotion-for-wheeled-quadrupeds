# 2. What deployers do BEFORE the first run (sim-only checks, checklists)

Every claim has a URL. Own reasoning marked INFERENCE.

## Checklists found

### NVIDIA Isaac Lab learning docs, "Simulation to Reality"
https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/.hotfixes/2026-11.3/87449422/before/latest/robot-learning-fundamentals/08-simulation-to-reality.html
1. Check the interface first: "tensor ordering, units, frame conventions, clipping, and timing"; randomisation cannot fix an incorrect interface.
2. Mismatch categories: dynamics / observations / actuation (motor strength, backlash, control delay) / task setup / software (units, joint ordering, action scaling, control frequency).
3. Measure likely mismatches before choosing a fix; randomise "plausible ranges, not arbitrary extremes".
4. Main diagnostic: run a simple scripted (not learned) policy in sim and on hardware, compare obs and actions; "If they differ, the problem is likely in the interface rather than the learned policy."
5. Same task metric in sim and hardware; record conditions + failure types.

### WATonomous pioneer_humanoid issue #335 (actuator modelling plan)
https://github.com/WATonomous/pioneer_humanoid/issues/335
- Datasheet -> armature = rotor inertia x gear^2; read drivers' Kp/Kd INCLUDING UNITS AND LOOP RATE and use same in sim.
- Gantry sysid: latency from ~100 samples (min/max), friction sweeps, per-joint step + chirp replayed in sim until real and sim overlay.
- One shared actuator config file read by both Isaac Lab (DelayedPDActuatorCfg) and MuJoCo sim2sim (actuator delay, armature, frictionloss); MuJoCo run at min and max delay.
- DR gains / armature / friction / delay +-20-30 %. Then sim2sim -> gantry -> ground. No numeric acceptance thresholds given.

### go2_sim2real (community Go2 deploy)
https://github.com/GaganBhusal/go2_sim2real
- Hoist / stand with feet off ground first; Ctrl+C -> damping shutdown; 2 s ramp to default stance; tilt > ~60 deg -> kp 0, kd 2 for 0.5 s (verified on harness).
- Joint order trap: Genesis groups by joint type (all hips, all thighs, all calves); SDK is leg-by-leg FR,FL,RR,RL. Explicit SIM2REAL / REAL2SIM index arrays.
- GAINS TABLE on real Go2: kp 40 / kd 1.0 -> "foot rattle and chatter on touchdown"; kp40/kd3 marginal; kp60/kd4 severe shudder; kp40/kd4.9 clean. Author: avoid EMA action filtering (phase lag broke the 50 Hz loop). Kd trained over 0.2-5.0, 4.9 near the edge -> suggests widening.
  INFERENCE: different robot (Go2 ~15 kg, geared 6.33:1), so not transferable numerically, but it is a practitioner report that kp 40 / kd 1 at 50 Hz chattered on contact. Our gains are fixed at kp 40 / kd 1, so the only lever is to make the sim reproduce the same low-damping behaviour (armature, joint damping, driver loop rate) and to check our policy for touchdown chatter in sim.

### ROBOTIS AI Sapiens sim2real docs
https://docs.robotis.com/docs/systems/aisapiens/development_guide/sim2real/ (search snippet)
- Check policy_joints names, observation terms AND ORDER, action scale / offset / clipping; then "dry run": full loop runs, no joint commands published.

### g1_deploy
https://github.com/Double7sBurger/g1_deploy
- Read-only check first (mode, tick advancing) before anything writes commands; rehearse exact hardware sequence in sim; lower robot only once policy running; contract.json (joint order, default pose, gains, action scale) dumped with randomisation OFF; MuJoCo benchmark is what catches scrambled joint order.

### r1-sparring-gym deploy contract
https://github.com/dundysm/r1-sparring-gym/pull/8
- deploy.py holds joint order, home pose, obs layout + scales, action clip, EMA filter + scale, per-joint kp/kd/torque caps; DeployLoop (robot-side reference loop from raw IMU + joint readings) is tested to reproduce the env's joint targets "exactly, step by step". Caught a stale-orientation bug (projected gravity from d.xmat one substep stale).

### Microduck (Pollen, mjlab) https://github.com/pollen-robotics/microduck_rl
- Export via script only (normaliser baked into ONNX); publish step asserts graph shape [1,61]->[1,14], runs on plausible inputs, "refuses NaNs or a constant output".
- infer_policy.py rehearses on CPU MuJoCo with the servo model and training delay; flags pin randomised params (voltage, voltage drop gain, firmware kp) to fixed values; --save-csv for sim-vs-real comparison. Regression tests on joint-index mappings, reward signs, NaN guards.

### Sim-to-sim as a gate
- Humanoid-Gym: Isaac Gym -> MuJoCo sim2sim; "the adjusted MuJoCo simulation closely mirrors the dynamics and performance of the real-world environment" (claim for their calibrated MuJoCo): https://arxiv.org/pdf/2404.05695
- kante2/go2_rl (mjlab fork) recommends deploying in unitree_mujoco first via loopback interface, same binary, then real NIC: https://github.com/kante2/go2_rl (search snippet)
- SuperMimic-Repro-Sim2Real (mjlab G1) documents sim2sim tests a policy must pass + ships onnx at older IR version for the robot's onnxruntime: https://github.com/whitealex95/SuperMimic-Repro-Sim2Real (search snippet)
  INFERENCE: onnxruntime / opset version on the Pi must match the export; test the exact artefact on an ARM / Pi-like env.

### PACE (ETH, open-loop replay sysid) https://arxiv.org/html/2509.06342v2
- Base fixed in air, ALL joints excited at once with chirps at joint-position-target level through the real PD, 20-60 s, 0.1-10 Hz; fit per joint armature, viscous damping, Coulomb friction, bias + one global delay (4n+1 params) with CMA-ES on joint-position MSE. Then train WITHOUT dynamics randomisation, zero-shot.
- Lessons: keep PD gains low for identification; SI units; excite >= 2x highest controller frequency; don't add parameters indiscriminately; "Include drive-side velocity filtering in simulation if it has a noticeable effect". Limitations: lower accuracy near electrical saturation; saturation limits treated as known.
  INFERENCE: this is a ~1-minute, robot-in-the-air experiment the hardware person could run BEFORE the first walk if we ship a ready script + the same chirp in our MuJoCo model; comparison then tells us armature/friction/delay mismatch without risking the robot. With kp 40 / kd 1 fixed this is cheap.

### Open-loop replay as a check
- Robotics handbook: replay recorded real actions in sim; if trajectory diverges immediately, simulator is wrong; validate with open-loop replay before closed-loop: https://panav.gitbook.io/robotics-handbook/robot-learning/sim-to-real (search snippet)
- CVPR 2022 workshop slides: joint trajectory following -> open-loop policy replay -> closed-loop: https://ai-workshops.github.io/building-and-working-in-environments-for-embodied-ai-cvpr-2022/Section-5-Real.pdf (search snippet)
- Spot RL kit: scripted command sequences (forward running, six directions at 1.5 m/s, random) logged on hardware 5x each; sim params fit to distribution distances; commands ramped from standstill to 4.0 m/s: https://arxiv.org/html/2504.17857v1

### Ramp protocol
- KAIST Hound: treadmill speed raised in 0.5 m/s steps up to 6.5: https://arxiv.org/html/2312.17507
- BP2 "adaptive command scheduling" bounds the command to within 1 m/s of current body speed in TRAINING: https://arxiv.org/html/2609.13289
  INFERENCE: if the deploy operator jumps the joystick to 7 m/s from rest but training always saw commands near body speed, the first command step is OOD; check our policy's response to a step command from 0 to 7 in sim (and to the ramp the operator will likely use).

### Pupper v3 (Stanford; mjlab-trained, Raspberry Pi 5, QDD-ish GIM4305 motors) - CLOSEST ANALOGUE TO US
- pupper-mjlab: tasks model obs + actuator delay (delay_min_lag / delay_max_lag); "policies trained without it walk in sim and shake on hardware". policy.json is a self-describing deploy contract (obs_spec, command_clip, ...); reference-table math has a NumPy mirror parity-tested against training torch AND the robot's C++ with golden fixtures: https://github.com/shayhacker/pupper-mjlab
- pupper_gait_deploy: https://github.com/cs123-stanford/pupper_gait_deploy
  - `download_policy.py --validate-only` checks obs layout vs controller's provider menu, network shapes, joint order, reference tables. Mismatch "is silent on the robot until the legs move".
  - Host tests + colcon tests on robot reproduce gait goldens.
  - Controller 520 Hz / repeat_action 10 = ~52 Hz vs 50 Hz training (rate mismatch they live with); phase from wall-clock, stored as double (float quantises after minutes); floor-mod vs truncating % bug on negative phase -> OOD input on backward/turn commands.
  - command_clip clamps teleop to trained range; effective cap = min(teleop scale, command_clip).
  - Monitor policy inference latency: "~19 ms of budget per policy step".
  - Fall e-stop max_body_angle 1.5 rad for new policies vs 0.52 for trusted walking (so early attempts don't trip it).
  - Per-motor kp_scale trims for weak/stiff motors.
  INFERENCE for us: (a) our deploy side must clip the command to the trained range and we should state what the policy does at the clip; (b) if the real loop runs at a slightly different rate than 50 Hz, our history buffer (6 frames) represents a different time span - test the policy in sim at 45 / 55 Hz policy rate.

### Solo-12 (ODRI, QDD, RL) https://ar5iv.labs.arxiv.org/html/2309.16683
- Transfer worked "on the very first try" with only state noise + PD gain randomisation (Kp U(-1,3) around 3); no actuator model, no mass/COM/friction randomisation needed. Authors attribute small gap to fast, low-inertia, high-bandwidth QDD actuators. Action computation 10 us on Raspberry Pi 4.
  INFERENCE: QDD legs (ours) generally have a smaller actuator gap than SEA (ANYmal) or high-gear (Spot knee lead screw); the bigger unknowns for us are the hub wheel loop and the torque-speed envelope at high speed.

### Voxel51 blog
https://voxel51.com/blog/sim-to-real-gap-diagnosis (search snippet, not opened yet)

### unitree_rl_mjlab
https://github.com/achrxme-1838/unitree_rl_mjlab (search snippet): real joint mapping test = move to default pose, then oscillate ONE joint at a time in hardware order.
