# Hardware speed estimate: m36b @6997 and e1 @7196 (5 Dec 2026)

These are model estimates, not hardware measurements. They combine three sources, all at command 7, straight 100 m,
33-35 rad/s wheel, measured leg curve and flip braking law:
- the 120-robot Monte Carlo of `eval_critic/run_limits.py`: random hardware mismatch, identical robots for both policies;
- the grass battery (football-field surfaces at 15 / 20 ms);
- the one-axis sweeps.

Definitions:
- **held** = steady sprint speed after the run-up.
- **mean** = 100 m / 100 m time, including the acceleration.

## 1. In simulation with no mismatch (upper bound)

| | held (m/s) | mean over 100 m (m/s) |
|---|---|---|
| m36b, 0 ms (D33 / N35) | 6.2 / 6.4 | 5.6-5.8 |
| e1, 0 ms | 6.2 / 6.4 | 5.6-5.8 |
| m36b, 20 ms | 5.6-5.8 | 5.2-5.4 |
| e1, 20 ms | 5.6-5.8 (+0.05) | 5.3-5.4 |

## 2. Monte Carlo of hardware mismatch, unloaded robots (58 of 120)

| Robot group | m36b held (p5 / median / p75) | e1 held | m36b mean | e1 mean |
|---|---|---|---|---|
| all unloaded | 4.46 / 4.95 / 5.23 | 4.44 / 4.99 / 5.29 | 4.56 (p5 3.81) | 4.59 (p5 4.10) |
| loop delay 0-10 ms | 4.91 / 5.24 / 5.55 | 4.86 / 5.32 / 5.55 | 4.85 | 4.86 |
| loop delay 10-18 ms | 4.56 / 5.08 / 5.21 | 4.72 / 5.12 / 5.28 | 4.62 | 4.71 |
| loop delay 18-26 ms | 4.18 / 4.68 / 4.86 | 4.26 / 4.71 / 4.92 | 4.36 | 4.35 |
| battery sag > 8 % | 4.23 / 4.79 / 4.97 | 4.30 / 4.77 / 5.03 | 4.37 | 4.42 |
| loaded 0-10 kg (all delays) | 3.25 / 4.75 / 5.05 | 3.44 / 4.76 / 5.06 | 4.32 | 4.34 |

**Paired, unloaded:** e1 − m36b is +0.045 ± 0.009 m/s held and −0.52 s over 100 m. Contact or self-collision runs: 15
of 58 for m36b, 8 of 58 for e1. Neither policy fell in any unloaded draw.

**Held-speed sensitivity** (linear fit on the unloaded robots, R² 0.87-0.90):
- actuator delay −0.025 m/s per ms;
- sensor delay −0.03 m/s per ms;
- battery sag −0.32 m/s per 10 %;
- leg kp −0.08 to −0.11 m/s per 10 %;
- kd −0.04 to −0.06 m/s per 10 % (both gains around nominal);
- leg torque −0.06 m/s per 10 %;
- wheel free spin +0.04 to +0.07 m/s per rad/s.

## 3. Football field (grass battery, nominal robot, 15 / 20 ms)

Change from dry, firm, flat ground (held about 6.05-6.13 m/s):

| Surface | held | mean (100 m time) |
|---|---|---|
| short turf, flat | ±0.0 | about 0 to −0.1 m/s |
| firm, bumpy (2 cm) | −0.2 to −0.3 | −0.35 |
| long grass, flat | −0.4 | −0.45 |
| long grass, bumpy | −0.6 | −0.65 |
| wet long grass, bumpy | −0.7 to −0.8 | −0.8 |

Neither policy fell on any surface. Self-contact runs: m36b 6 / 96, e1 15 / 96. Most of e1's contacts are light
wheel-to-wheel touches on turf.

## 4. Estimate for the hardware dash (unloaded, command 7)

| Scenario | assumptions | held (m36b / e1) | mean over 100 m |
|---|---|---|---|
| Best plausible | loop ≤ 10 ms, little sag, gains match, short dry turf | 5.2-5.5 / 5.3-5.5 | 4.8-4.9 |
| **Expected** | Monte Carlo median (mixed delay, sag, gains), short turf | **4.9-5.0 / 5.0** | **4.5-4.6** |
| Expected, long or bumpy grass | as above, −0.4 to −0.6 | 4.4-4.6 | 4.0-4.2 |
| Worst plausible | 20-25 ms, 10-15 % sag, kp ×0.8-0.9, long wet bumpy grass | 3.7-4.0 | 3.4-3.7 |
| Worst on gains | kp ×0.7 (the bounding gait switches off), plus the above | about 3.3-3.6 | about 3.0-3.3 |

The organisers' "5-5.5 m/s on hardware is very good" matches the expected row.

## 5. Not in the numbers above (risks with no data)

1. **Rear-knee overspeed.** At command 7 the rear knees spend about 15 % of the dash above the 12.2 rad/s zero-torque
   speed, up to 18-23 rad/s. If the knee driver faults or limits on over-voltage, the gait degrades or the robot stops.
   Keeping the knee under no-load needs about command 5. That gives 4.7-4.8 m/s held in an ideal sim, so roughly
   3.9-4.2 m/s on hardware with the Monte Carlo losses.
2. **Heat.** Front thigh RMS is about 25 N·m (65 % of peak) through the dash. Repeated runs could derate the legs.
   Each 10 % of leg torque lost costs about 0.06 m/s held, so this is small for one run.
3. **Wheel and hub-motor model.** No published data. The 33-35 rad/s band and the D / N bracket are our guesses.
4. **Falls inside the specification.**
   - 10 kg with the COM 7 cm forward, braking from 3-7 m/s: falls 6 / 6 for both policies.
   - Full reverse (−1) from a sprint at 0 ms: e1 falls 2 / 4, m36b 0 / 4.
