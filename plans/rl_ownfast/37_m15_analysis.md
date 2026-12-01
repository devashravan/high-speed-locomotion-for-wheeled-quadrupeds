# 37: m15 @3598 deep analysis (2 Dec 2026)

## The question

The owner added m15 @3598 (MoE side), calling it "currently most robust and fast". They asked for:
- its strong points;
- its limitations for a real 100 m run on the IIT Guwahati football field, and whether each can realistically be fixed;
- whether we are at the speed and robustness optimum.

## What was run

The matched battery, against r14d @89 (our candidate) and r9tb @89:
- **Method:** flip law, the same seeds as r14d.
- **Commit:** 820df8d.
- **Jit:** md5 58d5b1f0…, deploy.yaml identical to r14d except the vx / vy limits.
- **Server:** `analysis/{gate,gate_ms,grass2,cmdsweep}/m15_3598`.

Local runs used sim2sim with `--analyze`, the measured actuator and the flip law:
- 20 s at commands 6.5 and 7;
- combined commands at 12 s each.

## Results (m15 vs r14d)

| | m15 @3598 | r14d @89 |
|---|---|---|
| 100 m, cmd 7, 0 / 15 / 20 / 30 ms | 16.90 / 16.87 / 17.28 / 19.12 s | 16.86 / 16.36 / 16.43 / 16.65 s |
| held speed at cmd 6.5, 0 / 15 / 20 ms | 6.40 / 6.40 / 6.28 | 6.37 / 6.41 / 6.41 |
| mid-speed rms error, 0 / 15 / 20 ms | 0.136 / 0.304 / 0.370 (cmd 5.5 gives 6.0 at 15 / 20 ms) | 0.103 / 0.058 / 0.043 |
| dash contacts | only at 30 ms (5 of 12), plus kp 1.2 at 0 ms | none |
| obstacles, gate / multi-seed | **16/18 / 21/36** | 11/18 / 15/36 |
| grass v2, wheel-contact runs of 96 | **18** | 45 |
| grass: firm flat / dry turf / dry long bumpy | 17.10 / 18.03 / 24.64 s | 16.46 / 17.23 / 19.32 s |
| 10 kg corner-payload stops, falls (multi-seed) | 30/30 (pitch, about 0.9 s after the stop) | 19/30 (roll) |
| 10 kg corner-payload turn, vx 4, wz ±1 | 6/10 fall | 0/10 |
| payload group (multi-seed) | 48/85 | 65/85 |
| lateral vy at the vy ±1 cases / reverse | **0.97, 0.85 / −0.74** | 0.49, 0.53 / −0.45 |
| vx 6 + wz 0.6: wz achieved | **0.52** | 0.30 |
| vx 6 + wz 0.3: vx / wz achieved | 4.90 / 0.15 | 5.02 / 0.11 |
| slopes | 19/21 (1 fall, slope30_v5) | 20/21 |
| pushes, stand | 17/17, 5 mm drift | 17/17, 3 mm |

Hardware analytics, cmd 7 for 20 s from standstill, 0 ms (m15 vs r14d):
- **Rear calf on the torque-speed bound:** 52% vs 46% of the run.
- **Rear calf peak speed:** 22.2 rad/s, which is 183% of the 12.15 rad/s no-load speed.
- **Rear calf hard stop:** passed by about 0.14 rad, in both models.
- **Gait:** about 4 Hz bound with 34% flight.
- **Mechanical power:** about 1.1 kW mean; mechanical CoT 0.81 vs 0.80.
- **Clearance:** calf–trunk 0.048 vs 0.051 m.

## Conclusions

**Strengths**
- Contact margin: grass contacts are down 60%, and it does best on obstacles.
- Lateral, yaw and reverse authority.
- The fastest 100 m we have at 0 ms.
- Clean pushes and launch.

**Limitations, ranked for the field**
1. **Delay sensitivity.** At 15–20 ms it is 0.5–0.85 s slower than r14d, and it overspeeds mid commands by up to 0.5 m/s.
2. **Speed collapses in long or soft grass,** for example 24.6 s on dry long bumpy grass.
3. **Pitch-over when stopping with a loaded corner COM.** The loaded turn at 4 m/s also falls.
4. **Rear calf beyond no-load speed and into the hard stop.** This holds for the whole family, not only m15.
5. **Heading corrections at top speed cost about 1 m/s.**

**Optimum: no.** m15 and r14d sit at different points of the trade-off, and neither dominates.

## Codex discussion

**Round 0 (independent).**
Codex's own ranking of the risks:
1. Actuator margin and the rear calf hard stop.
2. Turf grip and rolling loss.
3. Lateral recovery and delay tails.
4. Energy and controllability.

Its proposed first actions:
- Calibrate the hardware envelope: encoder zero, stop geometry, current, voltage and temperature.
- Run a coast-down on the real lane.
- Measure end-to-end delay.
- Rehearse a staged speed-up with the driver.

**Round 1 (after the battery): CHANGE, accepted.**
- Loaded braking and turning go first: m15 falls in 30/30 corner-payload stops and 6/10 turns. A fall is final, with no rerun, and the hidden sim evaluation tests payload.
- Delay sensitivity stays high on the list.
- The 0 ms dash is a tie (gap 0.04 s).

**Agreed order of work**
1. **Loaded-stop fix.**
   - Run a matched-seed A/B of m15 with and without a loaded-stop teacher.
   - The teacher is r14d-style weight-3 hold rows on loaded stop and turn rows.
   - Test 10 kg corner stops from 3, 5 and 7 m/s at 0, 15 and 20 ms.
   - Primary outcome: fall rate. Also log peak pitch and stopping distance, so a "fix" that only brakes more softly is visible.
2. **Delay tracking.**
   - Per-delay mid-speed teacher rows (r5-style) on m15, or distil m15's contact margin into r14d instead.
   - Decide this after measuring the hardware loop delay.
3. **Hardware and field measurements, before choosing a command:** loop delay, a coast-down on the field (rolling resistance), and the calf stop geometry and derating.
