# 4. Cheap things to do in sim that most improve the real speed share

All recommendations are INFERENCE built on the sources cited (see files 1-3 for detail).

## Key number
Our target 5.5-6.0 m/s from a 6.4 m/s sim peak = 86-94 % retention.
- Published retention WITHOUT a modelled motor envelope / sysid: 49 % (Rapid Loco DR-only), 61 % (HACL Go1), 69 % (KAIST Hound w/o MOR).
  https://arxiv.org/html/2205.02824v1 , https://arxiv.org/html/2505.18429 , https://arxiv.org/html/2312.17507
- WITH a modelled torque-speed envelope: ~91-100 % (KAIST 6.5 sim -> 6.5 treadmill / 5.9 outdoor), 94 % (BP2 12.4 -> 11.65 outdoor). https://arxiv.org/html/2312.17507 , https://arxiv.org/html/2609.13289
- Spot: fitting friction + torque-speed envelope + 5 ms delay took hardware 3.7 -> 5.2 m/s. https://arxiv.org/html/2504.17857v1
=> 86-94 % is only seen in the published record when the sim's torque-speed limits are realistic.

## Ranked actions
1. Audit the motor envelope used in training against the real motors (legs AND the hub-wheel velocity loop): torque vs speed, any gear reduction between motor and joint (Isaac Lab #7479: Go2 calf missing ~1.92 reduction -> sim calf 2x speed, 0.52x torque, https://github.com/isaac-sim/IsaacLab/issues/7479), solver-side velocity caps. Evaluate the final policy with the envelope tightened 10-20 % and report peak speed; if it collapses, that is the first real-robot failure.
2. Deploy contract + step-exact parity test: a robot-side loop (raw IMU quaternion + joint readings -> obs -> ONNX -> targets) checked against env targets step by step; validate joint order/sign, default pose, action scale/offset/clip order, normaliser inside the ONNX, quat order, projected-gravity source (not stale xmat), wheel obs zeroing. Sources: r1-sparring-gym PR #8, strands-labs PR #4388, pupper_gait_deploy, microduck_rl, g1_deploy.
3. Measure buzz risk in sim: lag-1 autocorrelation of actions (Go2 PR #7: -0.70 = buzz on real robot) and touchdown chatter at kp 40 / kd 1 (go2_sim2real: kd 1 chattered on a real Go2). Check obs noise magnitudes vs realistic sensor noise (too much noise trained the buzz in PR #7).
4. Rehearse the operator's command profile: from rest, step and ramp to the deploy command; command beyond trained clip; slight loop-rate change (45 / 55 Hz; Pupper runs 52 Hz vs 50 Hz trained). Gate on speed ratio, not survival (g1_deploy).
5. Ship a hardware "first 10 minutes" package for the operator: robot hung; read-only sensor check (IMU level -> projected gravity ~ [0,0,-1]); one-joint-at-a-time mapping wiggle (unitree_rl_mjlab); fixed-base chirp on all joints at kp40/kd1 with the identical chirp script in our MuJoCo model for overlay (PACE, WATonomous #335); then ground at low speed, raising command in ~0.5 m/s steps (KAIST). Tilt e-stop with damping (go2_sim2real).
6. Speed margin: no source tests "robust at +10-20 % above target" directly. Indirect: KAIST trained commands to 7.0 and deployed 6.5 max; Rapid Loco and HACL commanded 6 / 7 and got much less. Reasonable INFERENCE: training/evaluating at commands above the deploy target is cheap insurance only if the gait at that command stays inside the real envelope; otherwise it teaches unrealisable swing speeds (Spot / BP2 symptom).
