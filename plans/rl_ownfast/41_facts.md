# 41 facts: robustness randomisation on top of m36b @6997 (5 Dec 2026)

Owner's request (verbatim): "start a training with the randomisation that should be done on top priority for increasing
robustness and decreasing the sim2real gap on top of m36b ... carefully analyse what changes should be done and what not".
Organisers: above 5-5.5 m/s on hardware is "very good"; winning needs as much as possible.

Constraints:
- deploy.yaml, PD gains, action scales, actor observations and network are fixed (training-side randomisation only).
- m36b's own training code (MoE side) is not in this repo. The way to fine-tune it here is the W33 task
  (`phase4_w33_env_cfg.py`, launcher `scripts/rl_ownfast/w33_train.sh`, stage file `scripts/rl_ownfast/w33.env`,
  trainer `xterra_loco/mjlab/rl/joint_bc_m22.py` TrackBCPPO). This is how pilot d1a resumed m36 @6797 (arm `d1a`).
- The TrackBCPPO copy loss holds the parent (here m36b) on sprint / stand / rest command rows at lambda 1000.
  There is a precedent for weakening it on flagged robots: `xt_jit` (m22 drifting-delay rows, XT_B4_JIT_BCW).
- Leg actuator: `xterra_loco/mjlab/actuator/measured_leg.py`. Per env: stiffness, damping, saturation_effort,
  velocity_limit_motor (the measured law scales by saturation_effort / sat_nominal and velocity_limit_motor / vel_nominal).
  Wheel plant: `wheel_plant` in `xterra_loco/mjlab/tasks/velocity/mdp/domain_randomization.py`.
- The mjlab observation manager supports delay_min_lag / delay_max_lag in policy steps (20 ms).
- 4 GPUs are on the server. The disk is at 318 / 320 GB.

## Evidence

**Limit battery** (`eval_critic/run_limits.py`, 33-35 rad/s wheel, measured leg curve, flip law, 2 seeds × D33 / N35).
Nominal 100 m: 17.66 s at 0 ms, 18.87 s at 20 ms.

| Axis | m36b | d1b_199 (R33 line) |
|---|---|---|
| leg kp ×0.8 / ×0.7 / ×0.6, 0 ms | 20.4 / 24.8 / 33.6 s; below 0.8 the bounding gait switches off (leg sat 0) | 20.3 / 22.6 / 25.8 |
| leg kp ×0.7, 20 ms | 22.4 | 21.1 |
| leg kp ×1.4 | self-contact 4/4 at 0 ms | – |
| leg kd ×0.7 / ×0.5, 20 ms | contacts 3/4, 1 fall, 22.3 / 24.6 s | 18.3 / 20.3, 1 contact |
| no-load speed of every motor ×0.9 / ×0.8 (battery sag) | 18.8 / 20.5 | 18.6 / – |
| leg torque ×0.8 / ×0.6 | 18.3 / 19.6 | 18.4 / – |
| actuator delay 15 / 20 / 25 / 30 / 40 ms | 18.2 / 18.9 / 19.5 / 21.2 (contact) / contacts every run | faster to 10 ms |
| sensor delay 10 ms on top of 20 ms actuator delay | contacts | – |
| wheel free spin 28 → 38 rad/s | smooth, 0.2 s per rad/s | – |
| rolling resistance ×2 / ×4, soft ground | 20.6 / 29.3, up to 24 s | – |
| noise ×5, encoder bias 0.08, gyro bias 0.2, IMU tilt 6° | under 0.5 s | – |

**Monte Carlo** (120 fixed random robots, every mismatch at once):

| | median t100 | held vx median | failures |
|---|---|---|---|
| m36b | 22.7 s | 4.9 m/s | 26 (2 falls, 22 self-contact) |
| d1b_199 | 20.5 s | 5.3 m/s | 38 (13 falls) |

- **What slows m36b most:** actuator delay, battery sag, payload, low kd, delay jitter, sensor delay.
- **What makes it fail:** high kp (+0.40), low kd (−0.39), delay.

**Where the speed comes from.** At 6 m/s the wheels are airborne about 80 % of the time and spin at about 30 rad/s. The legs
are torque-saturated 86 % of the time.

**Motor load** (owner's analysis, pasted 5 Dec):
- Front thigh: RMS 25 N·m, 65 % of peak. That is likely about 2.5× continuous torque.
- Rear knee: past its zero-torque speed (12.2 rad/s) for 14 % of the dash, up to about 18 rad/s. On hardware that means
  regeneration and over-voltage, with no motoring torque.
- About 1.25 kW mechanical draws 55-75 A from the 25.2 V pack, so roughly 10 % voltage sag. Every motor's top speed
  scales with that.

**What the training task randomises today** (W33 task, the one d1a ran):
- Already randomised: friction 0.25-1.5, encoder bias, payload / inertia, trunk pushes, yaw moment, actuator delay (per
  robot, held), wheel plant 33-35 (+15 % hedge).
- Not randomised: `leg_motor_law` runs with `exact_frac 1.0`, so every robot has the exact nominal leg motor. There is no
  leg kp / kd, torque or speed randomisation, and no sensor delay.

**Owner's motor-load analysis of m36b (pasted 5 Dec, summary):**
- RMS torque and time at the limit:
  - front thigh: 25 N·m RMS (65 % of the 40 N·m peak), at the limit 17-19 %;
  - rear knee: 22 N·m RMS, at the limit 49 %, p95 speed 18.4 rad/s, past its zero-torque speed 12.2 rad/s for 14 % of
    the dash;
  - front knee: p95 speed 11.2 rad/s;
  - rear wheels: at their limit 19-26 %.
- Mechanical power: about 1.25 kW mean, 1.67 kW peak.
- Gaps, most serious first:
  1. Rear-knee overspeed. The sim gives zero torque above 12.2 rad/s; the real motor regenerates, with possible driver
     over-voltage and no braking.
  2. Heat. The front thigh's RMS is likely about 2.5× its continuous rating.
  3. Battery sag of about 10 % at 55-75 A. Every motor's top speed shrinks with it.
  4. The wheel model is guessed.
  5. m36b runs 6.1-6.3 m/s against the maker's 5.0 m/s.
- The owner suggests capping the command so the rear knee stays under 12 rad/s, measured on CPU.

**Rear-knee speed against the command** (m36b, measured curve, flip law, seed 0, 100 m dash; measured on CPU on 5 Dec;
no-load speed of the knee joint is 12.2 rad/s):

| cmd | D33 0 ms: t100 / held / rear-knee p95 / time >12.2 | N35 0 ms | D33 20 ms | N35 20 ms |
|---|---|---|---|---|
| 5.0 | 21.9 / 4.80 / 10.8 / 0 % | 22.2 / 4.68 / 8.8 / 0 % | 22.0 / 4.77 / 10.0 / 0 % | 22.4 / 4.68 / 7.8 / 0 % |
| 5.5 | 20.5 / 5.19 / 12.9 / 7.9 % | 20.8 / 5.04 / 11.2 / 0 % | 20.7 / 5.11 / 14.8 / 12.9 % | 20.9 / 5.01 / 10.3 / 0.1 % |
| 6.0 | 18.9 / 5.70 / 16.3 / 15.8 % | 19.3 / 5.48 / 14.3 / 13.2 % | 19.6 / 5.40 / 16.4 / 15.2 % | 19.7 / 5.35 / 15.0 / 13.6 % |
| 6.5 | 17.9 / 6.16 / 18.5 / 15.8 % | 17.8 / 6.12 / 17.9 / 15.8 % | 19.2 / 5.58 / 17.1 / 15.4 % | 18.6 / 5.72 / 16.9 / 15.4 % |
| 7.0 | 17.9 / 6.20 / 18.6 / 15.7 % | 17.3 / 6.43 / 19.0 / 15.9 % | 19.2 / 5.55 / 17.6 / 15.5 % | 18.4 / 5.79 / 17.5 / 16.1 % |

- The front knee stays at or below no-load at every command (p95 about 11.3 rad/s).
- Front thigh RMS torque is 21-28 N·m, and grows with the command and with delay.
- Mechanical power is 1.0-1.4 kW on D33 and 0.65-1.2 kW on N35.
- A deploy cap at command 5 keeps the rear knee under no-load, but costs about 1.4 m/s held speed (6.2 to 4.8).
  The rear knee crosses no-load from command 5.5 (D33) or 6.0 (N35).
