# 45: speed headroom in simulation and on hardware (5 Dec 2026)

Owner's question: can we reach more speed in simulation and on hardware, keeping every safety margin? Consider delay,
actuators, noise, derating, terrain and mass; whether heating really matters over a 20 s dash; and whether the payload
dash can be faster.

**Sources:**
- d1b @199 dash traces: the delay-sweep cells of `run_limits`, D33 / N35 wheel plants, 6 seeds × 0 and 20 ms.
- d1b payload dashes with traces (local, D33, 0 / 15 ms).
- The 120-robot hardware Monte Carlo, one-factor sweeps, the grass battery and the m40 comparison.
- The problem statement (scoring, test rules).
- An independent estimate from Codex (judgement only; it did not run the code).

## 1. What limits top speed in simulation (d1b, command 7)

| Motor | Load over the 100 m dash | Status |
|---|---|---|
| Rear knee (calf) | p95 speed 18 rad/s = **1.45-1.5× its zero-torque speed** (12.2 rad/s); at the torque limit 50 % of top-speed time | **binding**, past the measured curve |
| Front knee | p95 11.2 rad/s = 0.92× zero-torque speed; at the limit 21-28 % | near its limit |
| Front thigh | RMS 24.6-26.1 N m = **64-67 % of peak** (38.7) for the whole dash; at the limit 16-24 % | **binding on torque, and the heat source** |
| Rear thigh | RMS 50-53 %, 0.35-0.4× no-load | headroom |
| Hip | RMS 13-20 %, 0.1× no-load, never saturated | unused |
| Wheel | 32-35 rad/s = its free spin; at the torque limit 50-63 %; airborne 80 % of the time | at its limit, but **not the cap**: the rim moves at 2.8-3.0 m/s while the body runs at 6+ m/s, so the speed comes from the legs' bounding |

- **Power:** mechanical mean 1.1-1.2 kW, p99 1.4-1.6 kW.
- **Policy capability:** commands 7.5 / 8 give no gain, so the policy is at the limit of this gait, not at the command
  limit.
- **Parameter sensitivities** (one-factor sweeps):
  - wheel free spin: about 0.2 s per rad/s (28 → 38 rad/s: 18.9 → 16.9 s);
  - body mass ×0.9 / ×1.1: −0.74 / +0.97 s;
  - leg kp ×1.2: −0.6 s (stiffer legs are faster);
  - battery sag ×0.9: +0.9-1.2 s.

**Where the time goes in a d1b dash:**

| | 0 ms | 20 ms |
|---|---|---|
| 100 m | 17.69 s | 17.46 s |
| held speed | 6.17 m/s | 6.20 m/s |
| time lost to the launch (t100 − 100 / held) | **1.46 s** | **1.32 s** |
| time to 3 / 5 m/s / 95 % of held | 1.13 / 2.61 / 4.09 s | 1.07 / 2.08 / 3.29 s |

m40 for comparison: launch loss 1.74 s at 0 ms, 95 % of held after 4.44 s.

### Simulation headroom

| Lever | Expected gain | Safe on hardware? |
|---|---|---|
| **Faster launch** (reach held speed sooner) | 0.2-0.5 s of the 1.3-1.5 s launch loss | yes, if the launch stays level (fixes the launch dip as well) |
| Higher top speed from the same gait | ≤ 0.1-0.2 m/s; every limb but the hips is at a limit | **no**: more top speed means more rear-knee overspeed |
| Command above 7 | none | – |
| Wheel free spin, mass, battery | 0.2 s per rad/s; 0.7 s per −10 % mass | plant properties, not ours to change |

**Conclusion:** at command 7 the policy is at the plant limit of its gait. The safe simulation headroom is the
**launch**, worth about 0.2-0.5 s. Top-speed gains would come mostly from pushing the rear knee further past its
zero-torque speed, which is the least-known hardware risk.

## 2. Hardware

**Expected, from the 120 random robots:** d1b unloaded held median 5.33 m/s (p5 4.80), mean over 100 m 4.95 m/s
(about 20.2 s). On long or bumpy grass, 0.4-0.6 m/s less. That is the organisers' "very good" band (5-5.5 m/s).

**What costs hardware speed** (per unit, d1b, from the random-robot fit and sweeps):

| Factor | Cost | Can we reduce it? |
|---|---|---|
| Battery sag | −0.32 m/s per 10 % | **yes, at test time:** fully charged pack, warm cells, check the voltage under load |
| Loop delay | −0.025 m/s per ms | partly: measure it; 15 ms (owner) costs about 0.4 m/s vs 0 ms in the sweep, but d1b is flat to 20 ms on dashes |
| Leg kp mismatch | −0.1 m/s per −10 %; the gait switches off below about ×0.75 | measure the real joint stiffness; train for it if soft |
| Grass | 0 to −0.6 m/s | pick the firmest lane if possible |
| Mass | heavier robot, slower | – |

**Hard limits found:**
1. **Battery current.** Estimated pack current (positive mechanical power / 0.75 / 25.2 V): mean 43-46 A, p99 66-74 A,
   peaks to 76 A. A sagging pack (lower voltage) needs about 10 % more current for the same power. **That is close to
   the 80 A BMS peak.** If the BMS trips, the run ends. Ask xTerra for the BMS peak-current duration and the pack's
   internal resistance.
2. **Rear-knee overspeed.** The rear knee spends about 15 % of a command-7 dash past its zero-torque speed (up to
   18-23 rad/s). The real driver may regenerate, trip on over-voltage, or limit. This is unknown and could end a run.
   A command of 5.0-5.5 keeps the knee under its limit, at 4.8-5.2 m/s held in the ideal simulation.
3. **Falls end the attempt** (problem statement: no re-run after a policy fall; two attempts, best counts). Robustness
   is worth more than a few tenths of a second.

### Hardware levers, ranked (safe first)

1. **Test-day procedure** (no training): fully charged battery; the firmest, smoothest part of the field; measured loop
   delay; full-throttle command only on the straight. Expected **+0.2-0.4 m/s** against a sagged pack or long grass.
2. **Faster, level launch** (training): +0.1-0.2 m/s of mean speed over 100 m (0.2-0.5 s). Plans 43 / 44 have not yet
   cracked it.
3. **Robustness to sag and soft kp** (training, plan 43 C's package): little speed in the median, but fewer failures
   on a weak robot. Loaded falls halved (12 → 6).
4. **Knee-safe gait** (training, if xTerra says overspeed is unsafe): needed for safety; it costs top speed unless the
   gait is retrained to keep the knee under its limit at 6 m/s.

## 3. Does heating matter over one 100 m dash?

**What we know:** the front thigh holds RMS 25-26 N m (64-67 % of the 38.7 N m peak) for the whole 17-20 s. The
rear-thigh RMS is about 50 %, the knees about 25 % of their 77 N m, the wheels about 21-25 %. With payload the thigh
RMS drops (10 kg: 55-66 %), because the policy slows down.

**What we don't know:** the actuator's continuous (rated) torque, winding resistance and thermal time constants.
xTerra hasn't published them.

**Estimate** (copper loss scales with the square of torque; one-pole thermal model):
- If the continuous rating is 30-40 % of peak (typical for this class), the front thigh dissipates (0.65 / 0.35)² ≈
  **3.5×** its rated copper loss during the dash.
- Small actuators have a winding time constant of about 1-3 minutes, so 20 s reaches roughly 15-30 % of the
  steady-state rise.
- That is about 0.5-1× the rated winding rise for one dash: warm, **within limits**.
- If the rating is only 25 % of peak, it is about 6.7× rated loss and about 1-2× the rated rise: **hot, at the edge**.

**Verdict:** one 20 s dash is very likely fine. Heating matters for:
- repeated runs without cooling (the case temperature accumulates);
- a hot day;
- a driver with thermal derating, which would cut torque mid-dash.

Two attempts are allowed. Rest the robot about 5+ minutes between runs and log the motor temperatures if the drivers
report them. **Don't train for heat.** Energy is small: about 22-24 kJ mechanical, about 30 kJ electrical, about 8-9 Wh
per dash.

## 4. Payload dashes (problem statement: at least 10 kg)

| d1b, rear trunk corner, D33, 0 ms | 0 kg | 5 kg | 10 kg | 12.5 kg |
|---|---|---|---|---|
| 100 m | 18.13 s | 19.48 s | 20.86 s | 21.61 s |
| held | 5.97 m/s | 5.53 | 5.15 | 4.95 |
| mechanical power | 1.20 kW | 1.16 | 1.12 | 1.09 |
| front-thigh RMS | 62 % | 60 % | 55 % | 53 % |
| rear-knee p95 / zero-torque speed | 1.49 | 1.23 | 1.18 | 1.14 |
| wheel at torque limit | 5 % | 4 % | 4 % | 4 % |

- Each kilogram costs about 0.08 m/s (about 0.27 s per 100 m).
- **The motors are less loaded with payload**, so payload speed is not motor-limited. The policy settles at about
  constant power and slows down, and stability is the binding constraint.
- d1b already keeps the most speed with payload (10 kg: 5.15-5.29 m/s held, against about 4.6 for m36b / m40), but it
  falls on loaded random robots (12 / 62, mostly a front load with sag at full speed).
- Arms with leg-motor randomisation and freer loaded sprints (plan 43 C, plan 44 E1 / E3) cut those falls to 6-7 at
  the same speed.

**Can payload speed rise on hardware?** In principle by about +0.2-0.4 m/s: the motors have room under load, and the
limit is the policy's chosen power. The binding constraint is stability (front-load pitch, sag). Plan: first keep C's
fall reduction, then train loaded dashes at a higher target with the copy released on loaded sprint rows and a pitch /
contact constraint. Expect +0.1-0.2 m/s realistically, and only if falls stay at or below d1b's.

## 5. Summary for the owner

- **Simulation:** the policy is at the plant limit of its gait at command 7. The safe headroom is the launch (about
  0.2-0.5 s). More top speed needs more rear-knee overspeed, which we should not buy blind.
- **Hardware:** expect about 5.3 m/s held and about 20 s per 100 m on firm ground; the plausible best is 5.5-5.7 held.
  The biggest no-training gains are a full battery, a firm lane and a known loop delay. The hard risks are the 80 A
  BMS peak and the rear-knee overspeed behaviour: ask xTerra.
- **Heat:** fine for one dash under normal assumptions. Rest between the two attempts.
- **Payload:** the motors have room. The limit is stability. A modest gain (+0.1-0.2 m/s) is possible after fall
  robustness.
- **Codex's independent estimate agrees:**
  - hardware gap dominated by sag, delay and kp;
  - launch is the safest lever;
  - heat fine for one dash, watch repeated runs;
  - payload gain small, stability-bound.

  Codex put the ceiling on the wheel. The traces contradict that: the wheels run at their free spin, but the body runs
  at twice the rim speed through the legs' bounding.
