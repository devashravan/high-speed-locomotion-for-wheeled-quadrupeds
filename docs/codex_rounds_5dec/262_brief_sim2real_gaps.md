# 262 — plan: close m36b's sim-to-real gaps (round 1: YOUR OWN plan)

Write `D:\inter iit\collab\262_codex_reply.md` EARLY and keep appending. Planning only: no evaluator runs, no training,
no installs. A literature search is running in parallel; I will merge it with your plan in round 2.

## Goal and constraints (team lead, 5 Dec)
- Our policy will be run on the REAL DHAV-Hy at 5 m/s+ by the organisers; stability there is what counts. The team has
  no robot; everything closes in simulation. Do NOT plan any "ask the organisers" step: they will not answer. Where a
  real-robot value is unknown, choose a conservative range ourselves, state it as an assumption, and test across it.
- Never change kp / kd or actuator values in deploy.yaml (fixed contract: kp 40 / kd 1 legs, wheel kd 0.5 velocity mode,
  50 Hz, 16 outputs, 360-dim proprioceptive history, blind). The competition rules forbid tuning behaviour to detect the
  evaluation setup, and changing the robot model / gains / interface in ways that do not match the real robot.
- Full joystick stick = the deploy.yaml lin_vel_x max (now 7.0); the hidden sim eval reads the same yaml. Never budget a
  speed loss without measuring it; the declared max may drop to 6.5 if 7 cannot be made robust.
- Motor derating is set aside for now (front thighs: brief periodic peaks, under the team's 35 % rule).

## Current model: m36b @6997 (code + stage file: `D:\inter iit\collab\clean_branch\stage58\m16p\train\stages\m36b.env`)
Nominal: peak 6.37-6.49 m/s, 100 m 17.5-17.9 s at wheel limit W 33-35 rad/s; 0 falls / self-contacts in the gate batteries.
Training randomisation now: action delay 0-30 ms per episode (XT_B_LAGS 0,2,4,6 policy steps? / actuator delay lag 0-7
substeps), drifting delay on 35 % of robots (0-20 ms, hold 20-500 ms, copy weight x0.1), W 33-35, foot friction, encoder
bias, base mass / COM, pushes, yaw moment, payload, leg motor law, sensor noise. NOT randomised: kp / kd, missed ticks,
IMU filter / mount tilt, motor behaviour above no-load speed, command ramps / combined stick inputs.

## Measured gaps (12 seeds per cell, W 34, measured leg curve, mirrored braking; failures by test: dash / 250 N push /
brake / 100 m on 4 cm uneven "un4")
| condition | cmd 5.75 | 6.0 | 6.5 | 7.0 |
|---|---|---|---|---|
| nominal | 0 | 0 | 0 | 0 |
| fixed 20 ms | un4 3 | 0 | un4 6 | un4 4 |
| per-step jitter 0-20 ms | un4 2 | un4 1 | un4 1 | un4 1 |
| drift 0-20 ms, hold ~100 ms | un4 2 | un4 2 | dash 1, push 1 | dash 6, push 4, brake 3, un4 1 |
| drift, hold ~500 ms | un4 1 | un4 2 | dash 2, push 1, un4 1 | dash 2, push 4, brake 1, un4 2 |
| stale sensors 20 ms | 0 | un4 4 | un4 2 | un4 6 |
| kp x1.2 | 0 | 0 | 0 (pitch 24 deg) | dash 2, push 3, brake 3 (pitch 71 deg) |
| fixed 30 ms | un4 9 | un4 8 | dash 7, push 4, brake 3, un4 5 | dash 5, push 7, brake 4, un4 8 |
- 0 failures at every command: noise x2, encoder bias 0.03, torque x0.8 / x0.9, battery sag, weak battery, kp x0.8,
  kd x0.8 / x1.2, friction 0.4 / 1.0, +15 % mass. Fixed 40 ms breaks every command.
- Failure mechanism under drifting delay (objective 4, 3 Dec): same-side front and rear wheels touch 80-160 ms after
  the delay jumps up. A history-based detector rule (shift the stance when the delay has just risen) cut touches in a
  scripted-jump replay from 56 to 16-20 of 90; never trained into a policy.
- Missed-tick screen (laptop, 6 ms base delay, previous target held, 3 seeds): same-side wheel gap at cmd 7 = 280 / 209 /
  153 / 145 mm at miss rate 0 / 2 / 5 / 10 %; at cmd 6 = 296 / 289 / 264 / 229 mm.
- Rear knee: in every sprint swing it extends at 18-25 rad/s (no-load 12.16); the sim gives 0 torque past no-load (the
  organisers' mirrored curve), a real motor brakes hard there (back-EMF). Same at 0 ms delay (gait, not delay).
- Speed under realistic factors: worst realistic middle-50 m mean 4.94 (cmd 5.75), 5.08 (6.0), 5.15 (6.5 / 7).
- Training history that FAILED: drift-only fine-tunes m22b / m23 / m23b (more drift share or a wheel-gap hinge: new
  failures in clean cells or no gain). m22 (drift on 35 %, copy weight x0.1) is the only one kept.
- Real-robot facts we rely on (public configs of the closest relative robot): PD on the motor drivers, policy 50 Hz on a
  Pi-5-class computer (~6 ms inference), drivers hold the last target on a short watchdog, 500 Hz IMU; the organisers'
  own training recipe randomises action delay 0-2 steps and PD gains x0.8-1.2.

## Read if useful
- `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\reports\DHAV Hy hardware and sim2real.md` and
  `...\research_notes\DHAV Hy hardware and sim2real\` (qdd_sim2real_literature.md, team_analysis_call_points.md).
- `...\plans\hw5_real_robot_plan.md`, `...\plans\obj4_sim2real_plan.md`, `D:\inter iit\collab\235_drift_fix_plan_final.md`.
- Evaluator copy with drift delay: patch `D:\inter iit\collab\obj5\patch_hs_lat.py`; sweep `D:\inter iit\collab\obj5\hw2_sweep.py`;
  `D:\inter iit\collab\obj5\zero5.py`; detector `D:\inter iit\collab\obj4\detrule.py`.

## What I want (round 1)
Your OWN step-by-step plan: which gaps to close and in what order; what the sim must model first (missed ticks, gain
spread, motor above no-load, IMU filter / tilt, command ramps / combined inputs) and with what ranges and why; how to
qualify (cells, seeds, gates, the declared-max decision 6.5 vs 7); how to train the fix (one combined fine-tune vs
staged; teacher / copy rows vs plain PPO; how to avoid what failed in m22b / m23 / m23b; how to keep speed and the
other skills); stop rules. Say what you would NOT do and why.
