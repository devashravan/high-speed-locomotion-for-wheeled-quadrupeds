# 1. Why sim-only locomotion policies fail / underperform on first hardware run

Notes written while reading (5 Dec). Every claim has a URL. Own reasoning marked INFERENCE.

## Ranking by how often a cause appears in the sources I read (count is rough, INFERENCE)
1. Interface / contract mismatch (joint order, scale/offset/clip, normaliser, obs layout, quaternion / gravity convention) - ~12 sources; silent, catastrophic, cheapest to catch.
2. Actuator envelope / motor model too optimistic (torque-speed, gear reduction, friction, voltage) - ~9 sources; THE dominant cause of lost top speed.
3. Latency / timing (delay missing in training -> shake; rate mismatch; WiFi) - ~8 sources.
4. Gains / damping too low -> chatter / buzz, sometimes from mis-sized obs noise - ~4 sources.
5. Battery voltage sag / torque drop - ~4 sources.
6. Contact / terrain / friction outside training range - ~3 sources (speed drops on softer or slippery surfaces).
7. Safety layers (watchdogs dropping robot, e-stop mapping, current protection) - ~3 sources.
8. Geometry / mass model wrong (asset 6 cm taller) - ~1-2 sources.

## Also: IsaacLab #7479 - joint vs motor space
https://github.com/isaac-sim/IsaacLab/issues/7479 : UNITREE_GO2_CFG used one motor group for all joints; calf has an unmodelled ~1.92 reduction -> sim calf torque capped at 23.5 Nm (0.52x real 45.43) and speed to 30 rad/s (~1.9x real 15.70). "policies can learn calf speeds that don't exist on hardware". Closed/fixed Sep 2026.
- mujoco_playground #270: real Go2 overshot with high kp/kd though fine in sim: https://github.com/google-deepmind/mujoco_playground/issues/270 (search snippet)
- MotrixLab PR #145: deploy code read wrong SDK field for joint velocity (qd vs dq): https://github.com/Motphys/MotrixLab/pull/145 (search snippet)

## Sources read

### g1_deploy README (community Unitree G1 deploy repo)
https://github.com/Double7sBurger/g1_deploy
- Joint-layout mismatch is SILENT: "the policy loads, the observation is the right size, and the actions drive the wrong motors." A dry run / ramp to default pose does NOT reveal it (target pose identical under all layouts); only a MuJoCo walking benchmark exposed scrambled order.
- Gains/default pose must come from a contract dumped with randomisation OFF: reading from a randomised env gave leg stiffness 146.7 vs nominal 200.
- Hardware-only bug: DDS library version (cyclonedds > 0.10.2) -> complex topics never match; sim-to-sim passes.
- Motor watchdog: if no lowcmd is sent (e.g. waiting on a prompt), robot drops.
- Robot "cannot hold its own default pose at these gains" -> must be hung until policy runs.
- Asset geometry: shipped Isaac Lab G1 asset stance 6 cm taller than current robot -> success 97.8 % -> 75.6 %, standing 100 % -> 0 %.
- "Read the speed ratio, not the survival rate."
- WiFi 50 Hz control loop warning; inference 0.016 ms vs 20 ms period.

### unitree_rl_gym issues
- #94 joint order (dof_names) for G1, Isaac Sim gives different order -> need explicit POLICY_TO_SIM remap: https://github.com/unitreerobotics/unitree_rl_gym/issues/94
- #45 Isaac Lab policy only stands on real G1; user suspects missing sin/cos phase obs: https://github.com/unitreerobotics/unitree_rl_gym/issues/45
- deploy_real README: hoist, damping mode, move to default pose, lower slowly: https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_real/README.md

### unitree_rl_mjlab (A2): has a "real joint mapping test" - move to default pose, then oscillate one joint at a time in hardware order
https://github.com/achrxme-1838/unitree_rl_mjlab (search snippet; to verify)

### Isaac Lab discussion #4440: observations on real robot "out of the distribution"
https://github.com/isaac-sim/IsaacLab/discussions/4440
- 0 replies. Symptom worth noting: actions on the robot sat almost all at -1 / +1 (saturated) -> classic sign of OOD observations. Unresolved.

### Projected gravity / quaternion conventions
- legged_gym PR #54: someone proposed quat_rotate instead of quat_rotate_inverse for projected gravity; commenter explains inverse is correct (gravity in body frame). Shows people get this wrong: https://github.com/leggedrobotics/legged_gym/pull/54
- OmniIsaacGymEnvs #168 asks the same question: https://github.com/isaac-sim/OmniIsaacGymEnvs/issues/168
- Isaac Lab 3.0 switched WXYZ -> XYZW; mixing them -> humanoid spawned upside down (up-vector z -0.998 instead of +0.997): https://github.com/isaac-sim/IsaacLab/issues/8534 , https://github.com/isaac-sim/IsaacLab/pull/8708
- SciPy Rotation.from_quat default is scalar-last (xyzw): https://github.com/2toinf/X-VLA/issues/93
- MuJoCo-specific: r1-sparring-gym deploy-contract parity test found the env computed projected gravity from d.xmat, which after mj_step is one 5 ms substep stale (real IMU is not). Fixed by using qpos quaternion. https://github.com/dundysm/r1-sparring-gym/pull/8
  INFERENCE: worth checking our mjlab obs pipeline for the same xmat staleness (same engine).

### walk-these-ways (Go1)
- README: "Make sure your Go1 is hung up" before low-level control; issues #82/#69 "after pressing R2, robot did not stand up / stays still": https://github.com/Improbable-AI/walk-these-ways , https://github.com/Improbable-AI/walk-these-ways/issues
- IsaacLab discussion #254: user found WTW's kp 20 "didn't work that great", raised to 30; WTW uses a lag buffer for actuator delay: https://github.com/isaac-sim/IsaacLab/discussions/254

### Open Duck Mini / hobby builders
- Builder diary: lists gaps = servo backlash, floor slipperiness, motor output changes with battery level, sensor noise, comm delay; biggest real problem = insufficient instantaneous torque from voltage drops + servo-to-servo variation: https://note.com/big_buddha0794/n/nccdcb712a715?hl=en
- open-duck-mac: sim motor limit +-3.23 Nm is ~70 % above the STS3215 catalogue rating (~1.86 Nm): https://github.com/fport/open-duck-mac
- SeanEZhou/openduck: upstream IMU latency randomisation was applied to an unused signal (inert!) -> DR that silently does nothing: https://github.com/SeanEZhou/openduck
  INFERENCE: audit that each DR term in our env actually reaches the observation/actuator it is meant to.

### Microduck (Pollen Robotics, mjlab) https://github.com/pollen-robotics/microduck_rl
- "actuator fidelity is most of the sim2real gap" -> they replaced ideal PD with a servo model (voltage control, back-EMF, Coulomb/Stribeck/load friction, firmware 1 A current limit), randomise battery voltage + load sag + delay + friction.
- Policies trained with 15-30 ms delay "stand still without it" (sim run without delay) -> delay must be present at deploy-rehearsal too.
- Observation NORMALISER baked into ONNX via export script; hand-converted checkpoint -> policy sees unnormalised inputs. Publish step refuses NaNs or constant output.
- Simplified collision geometry made "falling cheap" in sim.

### Go2 community deploy, gains on real robot https://github.com/GaganBhusal/go2_sim2real
- kp 40 / kd 1.0 -> "foot rattle and chatter on touchdown"; needed kd ~4.5-4.9. EMA action filter added phase lag that broke the 50 Hz loop.

### Go2 real-robot 25 Hz buzz (topguns837/Quadruped_Go2_Locomotion PR #7)
https://github.com/topguns837/Quadruped_Go2_Locomotion/pull/7
- Real Go2 showed "~24.9 Hz every-tick ("Nyquist") oscillation" at 50 Hz policy. Diagnosed in MuJoCo: training-level OBSERVATION NOISE reproduced the buzz; obs delay up to 40 ms did not. Measured real joint-vel noise floor ~0.06 rad/s vs training noise 1.5 -> "~25x too large and trained the buzz in".
- Fixes: noise 0.3, armature added, PhysX joint-speed clamp removed, gain DR x0.8-1.2, kp/kd 40/0.8 -> 50/1.0, 6-frame history as "root fix", optional deploy 5 Hz EMA (lag-1 autocorr of actions -0.70 -> +0.40, gyro RMS -28 %). Hardware-validated (3 runs) for the low-pass variant.
  INFERENCE: lag-1 autocorrelation of actions is a cheap sim metric: strongly negative = alternating every tick = buzz risk. We can measure it on our policy now.

### Missing action scale / offset / normaliser at export
- strands-labs/robots PR #4388: exported Isaac Lab actor carried no joint order, action scale, offsets; raw outputs sent -> standing target off by 1.7267 rad, 9/12 joints > 0.3 rad off. Also clip-then-scale order bug. https://github.com/strands-labs/robots/pull/4388
- G1-Unitree-Ros2-Docker: export script kept only 2-D "weight" tensors, dropping 1-D normaliser buffers -> extreme erratic actions; "confirmed root cause of multiple real-robot instability episodes": https://github.com/marceauguigui/G1-Unitree-Ros2-Docker (search snippet)
- IsaacLab discussion #2530: apply training obs normalisation; actions clamped as in training; same frequency: https://github.com/isaac-sim/IsaacLab/discussions/2530

### Blogs (lower quality, secondary)
- "Stop the Shake" (2026): jitter <- latency or Kp mismatch: https://www.opodab.com/2026/08/sim2real-legged-locomotion-isaac-lab.html (search snippet)
- PM-FSM (A1): main challenges = control latency + obs noise; randomised "missing" control steps: https://arxiv.org/pdf/2109.12696 (search snippet)
- Co-jump: real execution has lower torque in dynamic jumps than ideal sim actuator: https://arxiv.org/pdf/2602.10514 (search snippet)

### Berkeley Humanoid (arXiv 2407.21781) - design + sysid lessons
https://arxiv.org/html/2407.21781v1
- Avoid hard-to-model structures (actuators directly at joints / linear mapping); CAD rotor inertia + simple per-actuator friction experiments; limitation: torque-current non-linearity near saturation should be identified for more dynamic motion.
  INFERENCE: high speed = near torque saturation, the region they flag as least modelled.
