# 41: robustness randomisation on top of m36b @6997 (Claude's proposal, 5 Dec 2026)

Owner's request: start a training from m36b with the randomisation that matters most for robustness and the sim-to-real
gap. Organisers: above 5-5.5 m/s on hardware is "very good"; winning needs as much as possible.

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

## Proposal: do

Everything here is training-only. deploy.yaml, gains, actor observations and the network are unchanged.

1. **Leg PD gain spread per robot.**
   - kp ×U(0.75, 1.15), kd ×U(0.75, 1.30), plus ±5 % per joint.
   - Gains are written to the actuator's per-env stiffness and damping and reset each episode.
   - Reason: the strongest single sensitivity, and the strongest failure correlate in the Monte Carlo.
2. **Supply sag per robot.**
   - One factor s ~ U(0.85, 1.0) scales the speed axis of every motor:
     - legs: `velocity_limit_motor`, so the measured curve and the knee's zero-torque speed shrink with it;
     - wheels: the no-load speed after `wheel_plant`.
   - Reason: the second-largest Monte Carlo slowdown; the pack sags about 10 % under dash current.
3. **Leg torque derate (heat).** `saturation_effort` ×U(0.8, 1.0) per robot. It scales the measured curve too.
4. **Knee overspeed.** Penalise rear and front knee speed above 0.9 × the robot's zero-torque speed (about 11 rad/s
   nominal; lower under sag). This is a small hinge, not a cap.
   - Alternative: cap the deploy command, measured on CPU (see below).
5. **Delay mix.** Add 25 ms (lag 5) and keep 0 / 10 / 15 / 20 / 30. Sensor delay is not added separately (see "do not").
6. **Copy pull.**
   - 70 % of robots draw items 1-3; 30 % stay exactly nominal.
   - On randomised robots the copy-to-m36b weight is ×0.1, so PPO adapts the gait there.
   - Nominal robots keep the full copy, so m36b's behaviour on the nominal robot is held.
   - Mechanism: the same per-robot flag pipeline as m22's drifting-delay rows (`xt_jit`).

**Run.**
- Full resume of m36b @6997 in the W33 task, anchor and init = m36b, 300 updates.
- No cross-policy teacher (clean attribution).
- Wheel at the 33-35 endpoint with the 15 % hedge.

## Proposal: do not

- **Sensor delay through the observation manager.** Its unit is one policy step (20 ms), which is too coarse. The sweep
  shows that sensor delay at 0 ms costs the same as actuator delay of the same size, so the loop delay is covered by the
  actuator lag set.
- **Rolling resistance or soft ground.** The surface is unknown and the cost is large. Do it as a second stage once the
  venue surface is known.
- **Sensor noise, bias, gyro or tilt changes.** Already robust.
- **Wider wheel band.** Smooth and robust down to 28 rad/s.
- **Reverse-from-sprint fall and loaded stops.** These are command and behaviour issues, not randomisation. They need a
  separate stage.
- **Actor observations, deploy gains, action scales, network.** Fixed by the contract.

## Gates for the result (2 seeds; 6 for promotion)

- Nominal 0 ms dash ≤ m36b + 0.2 s on all four plants; 20 ms ≤ m36b.
- Limit battery:
  - kp ×0.8 ≤ 19.0 s and kp ×0.7 ≤ 21 s at 0 ms;
  - kd ×0.7 at 20 ms with zero contacts;
  - battery sag ×0.9 ≤ 18.5 s.
- Monte Carlo: median t100 ≤ 21.5 s, failures ≤ 20 / 120, falls ≤ 2.
- No new failures in the gate (obstacles, slope, payload, stand).

## Risks

- **Different reward:** m36b was trained on the MoE side (its own teacher and reward). Our W33 task is m22-based, so the
  critic and reward differ. d1a ran the same way (m36 resumed in W33) and kept its 0 ms speed over 200 updates.
- **Disk:** the server disk is at 318 / 320 GB, shared quota.
