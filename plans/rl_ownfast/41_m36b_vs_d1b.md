# m36b @6997 vs d1b @199: full comparison (5 Dec 2026)

**What the two are:**
- **m36b @6997:** the owner's MoE-line checkpoint.
- **d1b @199:** plan 40 pilot B. It is R33 (r14d on the 33-35 rad/s wheel) taught m36's 0 ms sprint for 200 updates.

**Test conditions:** every run uses the measured leg curve, the flip braking law (unless stated) and training-level
sensor noise.
- "Wheel plants" = the judges' 33-35 rad/s wheel (D33 / D35 = more damping, N33 / N35 = weaker motor).
- `run_sim2real` base groups and the gate use the nominal 40 rad/s wheel; all `run_limits` cells use D33 / N35.

**Cell notation:**
- Runs per cell are 2 seeds × 2 plants unless stated.
- `f/s/b` = runs with a fall / self-contact / trunk contact.

Summaries are on the server under `analysis/m35_compare/`: `cmp_*.txt`, `d1b_e1_limits.txt`, `mc_m36b_e1.json`.

## 1. Speed on the judges' wheel (100 m at command 7)

| | m36b peak / held / t100 | d1b peak / held / t100 |
|---|---|---|
| D33, 0 ms | 6.28 / 6.19 / 18.0 | 6.09 / 5.97 / 18.1 |
| D33, 15 ms | 5.95 / 5.85 / 18.5 | 6.25 / 6.11 / 17.7 |
| D33, 20 ms | 5.67 / 5.56 / 19.2 | 6.17 / 6.05 / 17.9 |
| D35, 0 / 15 / 20 ms, t100 | 17.6 / 18.2 / 18.9 | 17.5 / 17.1 / 17.3 |
| N33, 0 / 15 / 20 ms, t100 | 17.7 / 18.3 / 18.9 | 17.7 / 17.3 / 17.4 |
| N35, 0 ms | 6.49 / 6.40 / 17.4 | 6.46 / 6.36 / 17.2 |
| N35, 20 ms | 5.91 / 5.80 / 18.5 | 6.43 / 6.33 / 17.0 |
| Delay sweep (D33 + N35), t100 at 0 / 10 / 20 / 25 / 30 / 40 ms | 17.66 / 17.75 / 18.87 / 19.47 / 21.23 / 22.58 | 17.67 / 17.28 / 17.44 / 17.55 / 17.83 / 19.49 |
| Contacts in that sweep | 1 at 30 ms; 4 at 40 ms (1 trunk) | wheel-wheel 2 at 25 ms, 4 at 30 ms, 4 at 40 ms; **50 ms: 2 falls** |
| Wheel free spin 28 → 38 rad/s, 0 ms | 18.93 → 16.94 | 19.82 → 16.90 |
| Wheel free spin 28 → 38 rad/s, 20 ms | 20.10 → 18.06 | 19.25 → 16.71 |
| Command 5 / 6 / 7.5 / 8, 0 ms | 22.11 / 19.22 / 17.64 / 17.72 | 21.34 / 18.36 / 17.72 / 17.98 |

**Command sweep** (nominal wheel), held speed and error at 0 ms:
- m36b undershoots by 0.6-0.7 m/s at commands 5.5-6.75.
- d1b tracks within about 0.2 m/s up to 6.5.
- At 20 ms, d1b's held speed at command 7 is 6.56 against m36b's 5.99.

**Tracking (gate):** mid-speed rms error 0.29 (0 ms) / 0.32 (20 ms) for m36b, 0.14 / 0.09 for d1b.

## 2. Hardware mismatch, one factor at a time

### 2a. Gains, motors and battery

| Factor (t100, falls) | m36b 0 ms | d1b 0 ms | m36b 20 ms | d1b 20 ms |
|---|---|---|---|---|
| leg kp ×0.6 / ×0.7 / ×0.8 | 33.6 / 24.8 / 20.4 | 25.8 / 22.6 / 20.3 | 31.3 / 22.4 / 20.3 | 24.4 / 21.1 / 19.3 |
| leg kp ×1.2 / ×1.4 | 17.1 / 18.3, s 4/4 | 17.1 / 16.9, clean | 20.6 s1 / 21.3 s4 | 17.4 / 21.2 s4 |
| leg kd ×0.5 / ×0.7 | 18.7 / 17.9 | **21.0 / 18.8** | **24.6, 1 fall / 22.3 s3** | 20.3 s1 / 18.3 |
| battery sag ×0.9 / ×0.8 | 18.8 / 20.5 | 18.6 / 21.1 | 19.9 / 21.6 | 19.2 / 21.6 |
| **battery sag ×0.7** | 23.0, clean | **falls 4/4** | 24.3, clean | **falls 3/4** |
| leg torque ×0.8 / ×0.5 | 18.3 / 20.9 | 18.4 / 21.4 | 19.7 / 21.5 | 18.0 / 21.1 |
| sensor delay 10 / 20 / 30 ms | 17.8 / 18.9 / 21.2 s1 | 17.3 / 17.4 / 17.8 **ww 4/4** | 21.1 s1 / 22.4 / 24.2, 1 fall | 17.8 s3 / 20.0 s4 / 27.3, **2 falls** |

### 2b. Sensors

| Factor (t100, contacts) | m36b 0 ms | d1b 0 ms | m36b 20 ms | d1b 20 ms |
|---|---|---|---|---|
| sensor noise ×3 / ×5 | 18.0 / 19.0 | 18.2 / 19.1 | 19.1 / 19.9 | 17.9 s2 / 18.7 s2 |
| encoder bias, gyro bias, IMU tilt | ≤ +0.5 s | ≤ +0.7 s | ≤ +0.7 s | ≤ +1.1 s |
| per-joint gain and torque spread 0.3 | 18.8 | 19.1 | 20.2 | 19.4 |

### 2c. Ground

| Factor (t100, contacts) | m36b 0 ms | d1b 0 ms | m36b 20 ms | d1b 20 ms |
|---|---|---|---|---|
| friction 0.2 / 0.4 | 20.1 / 18.1 | 20.2 / 18.4 | 22.4 / 19.7 | 20.6 / 18.5 |
| rolling resistance ×2 / ×4 | 20.6 / 29.3 | 20.9 / **33.2** | 21.3 / 26.9 | 20.2 / 27.6 |
| soft ground (0.07 / 0.1) | 20.3 / 24.3 | 18.7 / 21.8 | 18.4 / 21.1 | 20.3 / 20.9, **contacts every run** |

### 2d. Robot-model mismatch (`run_sim2real mm_*`, nominal wheel, 2 seeds)

- **At 0 ms both are clean in every cell.**
- **At 20 ms:**
  - m36b gets self-contacts with low kd, 20 % sag and sensor delay 10 / 20 ms (pitch up to 25°).
  - d1b is clean in every cell and 1.2-1.7 s faster.
- Sensor delay 20 ms on top of 20 ms actuator delay: m36b 22.3 s with contacts; d1b 18.1 s, clean.

## 3. 120 random hardware robots (identical draws)

| | m36b | d1b |
|---|---|---|
| Failures: all / falls / not finished | 26 / 2 / 2 | 38 / 13 / 13 |
| Unloaded (58): falls, contacts | 0, 15 | 1, 15 |
| Unloaded: held median / p5 | 4.95 / 4.46 | **5.33 / 4.80** |
| Unloaded: mean over 100 m, median | 4.56 | **4.95** |
| Loaded 0-10 kg (62): falls, contacts | 2, 11 | **12**, 23 |
| Loaded: held median | 4.75 | 5.18 |

- **d1b's loaded falls:** 10 of 12 have a front payload, heavier than average (6.2 kg) and with more sag. They happen
  mid-sprint at 5-15 s.
- **m36b slows down when loaded and survives.**

## 4. Payload and COM

| Test | m36b | d1b |
|---|---|---|
| Dash, 2.5 / 5 / 10 / 12.5 kg on a rear trunk corner, 0 ms | 18.6 / 19.4 / 22.2 / 28.5, no falls | 18.5 / 19.0 / 20.3 / 21.0, no falls |
| Same, 20 ms | 19.5 / 20.1 / 21.9 / 26.7 | 18.0 / 18.6 / 19.8 / 20.5 |
| Stop from 7 with 10 kg on a trunk corner | clean, 0 and 20 ms | clean at 0 ms; wheel-wheel 2/4 at 20 ms |
| Gate payload (10 kg, whole-robot COM ±7 cm, stops and turns), flip | 10/17, 7 falls | **13/17, 4 falls** |
| Gate payload, plateau law | 10/17, 7 falls | 14/17, 3 falls |
| Multi-seed payload (85 runs) | 52/85, 33 falls | **63/85, 22 falls** (16 contacts) |
| Wheel plants: 10 kg stop and turn (COM ±7 cm) | falls 2/2 on 3 plants, 1/2 on N35 | falls 1/2 on every plant |
| Derated dash with 10 kg in a corner (torque 0.85, 20 ms) | 26.4 s, clean | 25.4 s, clean (pitch 23°) |
| Slope 25° / 30° with 10 kg (multi-seed) | 5/5 / 0/5 | 5/5 / 0/5 |

## 5. Pushes

| Test | m36b | d1b |
|---|---|---|
| Trunk push 150-450 N at 3.5 m/s | 1 fall at 450 N | no falls; faster |
| Trunk push 150-450 N at 7 m/s | 1 fall at 450 N | no falls; light contacts at 350-450 N |
| Gate push (250 N) | 17/17 | 17/17 |
| Wheel plants, 3 × 250 N | clean | clean |
| 250 N on a leg (calf or thigh), 12 runs | 4 falls | 3 falls |

## 6. Terrain

| Test | m36b | d1b |
|---|---|---|
| Uneven 2-12 cm at command 5 | no falls; contacts from 8 cm | no falls; more contacts; faster |
| Uneven at command 7 | 10 cm 1 fall, 12 cm 1 fall | 12 cm 1 fall; much faster (12 cm: 17.3 vs 24.2 s) |
| Uneven 8 cm on the wheel plants | clean, 39-42 s | **1 fall (D35)**, 28-32 s |
| Blocks 10 / 12 / 15 cm, command 4 | 0 / 0 / 2 falls | 0 / **2** / 3 falls |
| Step 10 / 15 cm, command 3 | 0 / 3 falls | **2** / 4 falls |
| Gate obstacles, flip | 16/18 | **11/18 (2 falls, 5 self-contacts)** |
| Multi-seed obstacles (36) | **23/36, 0 falls** | 15/36, 1 fall, 21 contacts |
| Slopes 10-20° at command 2 / 4 | clean | clean, but slower climbing (20° at command 4: 15.5 vs 13.0 s) |
| Slope 25° / 30° at command 4 | 1 / 3 falls | 1 / 2 falls |
| Slope 30° at command 2 | 0 falls, 4 trunk contacts | 0 falls, 4 trunk contacts, 55.9 s |
| Gate slope, flip | 17/21, 2 falls | 19/21, 0 falls |
| Slope battery (screen set) | see section 9 | see section 9 |

## 7. Grass (football field, 15 / 20 ms, 96 runs each)

| | m36b | d1b |
|---|---|---|
| Falls | 0 | 0 |
| Self-contact runs | 6 | 17 (light wheel-wheel on turf) |
| Dry firm flat: t100 / held | 17.8 / 6.05 | 16.5 / 6.57 |
| Long grass, bumpy: t100 / held | 20.3 / 5.50 | 19.4 / 5.67 |
| Wet long grass, bumpy: t100 / held | 21.0 / 5.41 | 19.7 / 5.60 |

## 8. Manoeuvres and commands

| Test | m36b | d1b |
|---|---|---|
| Stop from 7 → 0 | clean | clean |
| 7 → −2 (outside the deploy range) | **0 ms: 4/4 falls** | clean |
| 7 → −1 / −0.5 (in range) | clean (pitch up to 25°) | clean (pitch up to 9°) |
| Turn at command 7, yaw 0.5 / 1.0 / 1.5 | 3.0 / 3.0 / 2.5 m/s | 5.0-5.8 / 2.7 / **1.2-1.7** m/s |
| Turn at command 5, yaw 0.5 | 3.6-3.9 | 4.1-4.6 |
| Random commands, 30 s | clean | clean, faster |
| Sideways 0.5 at 5 m/s | 4.5-4.6 | 4.0-4.1 |
| Stand 30 s, noisy sensors, 10 kg | clean | clean |

## 9. Slope battery and 6-seed sweeps (added 5 Dec, 05:10)

**Slope battery** (screen set, flip law; ok / n over 0 / 15 / 20 ms × 2 m / 10.5 m ramps × 3 seeds; climb speed in m/s):

| Grade, command | m36b ok / n, climb v | d1b ok / n, climb v |
|---|---|---|
| 20°, command 1 / 2 / 3 | 18/18 0.48, 18/18 1.12, 18/18 1.88 | 18/18 0.33, 18/18 0.94, 18/18 1.72 |
| 20°, command 4 / 5 | 18/18 2.67, 18/18 2.92 | 18/18 2.16, **16/18** 2.45 |
| 25°, command 1 / 2 / 3 | 18/18 0.40, 18/18 0.92, 18/18 1.60 | 18/18 0.22, 18/18 0.65, 18/18 1.29 |
| 25°, command 4 / 5 | 18/18 2.12, **11/18** 2.18 | **17/18** 1.68, **8/18** 1.89 |

- d1b climbs 0.15-0.5 m/s slower at every grade and command.
- It fails a few more steep, fast climbs.
- Descent error is about the same.

**6-seed sweeps** (12 runs per cell: 6 seeds × D33 / N35; t100 and self-contact runs):

| Cell | m36b | d1b |
|---|---|---|
| Delay 0 / 10 / 15 / 20 ms | 17.59 / 17.74 / 18.17 / 18.88, clean | 17.68 / 17.26 / 17.29 / 17.46, 1 wheel-wheel at 20 ms |
| Delay 25 / 30 ms | 19.52 (1) / 21.46 (4) | 17.56 (**7**) / 17.85 (**12**), all wheel-wheel touches, no falls |
| Delay 40 / 50 ms | 23.05 (9) / 24.47 (12) | 19.75 (12) / 25.72 (12), **5 falls at 50 ms** |
| kp ×0.6 / ×0.7 / ×0.8, 0 ms | 33.5 / 24.6 / 20.4 | 25.8 / 22.6 / 20.3 |
| kp ×1.2 / ×1.4, 0 ms | 17.1 (3) / 18.5 (12) | 17.1 / 16.9, clean |
| kp ×1.2 / ×1.4, 20 ms | 20.6 (5) / 21.3 (10, 2 trunk) | 17.4 / 21.1 (11) |
| kd ×0.5 / ×0.7, 20 ms | 24.6, 1 fall (9, 12 trunk) / 22.1 (11) | 20.2 (2) / 18.3, clean |

## Summary

- **d1b is the faster policy wherever there is delay or mismatch.**
  - 15-20 ms on the judges' wheel: +0.4-0.5 m/s held, 1.0-1.5 s per 100 m.
  - Unloaded random robots: +0.35 m/s.
  - It tracks better (rms 0.14 vs 0.29) and is less sensitive to low kp, low kd, model mismatch, sensor delay at 0 ms
    and grass.
  - At 0 ms with no mismatch the two are equal.
- **m36b is the safer policy with load and in rough contact.**
  - It slows down when loaded, so its random-robot falls are 2 against d1b's 12.
  - Fewer obstacle and step falls and contacts.
  - Fewer contacts on soft ground and at 25-30 ms delay.
  - Survives a 30 % battery sag, where d1b falls.
- **Both fail:**
  - braking with 10 kg and the COM 7 cm forward (m36b worse);
  - 15 cm steps or blocks;
  - 30° slopes at command 4.
