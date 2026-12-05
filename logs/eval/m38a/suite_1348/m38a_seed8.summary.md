# DHAV-Hy evaluation suite: team scorecard

Team evaluation in MuJoCo. It does not predict the hidden judge evaluation, and passing it does not certify hardware readiness.

- checkpoint: `/home2/home/narmety_vamshi/rith_wheeltest/m38a/pkg/final.pt` (sha256 `3f85b49fdfae3d3f`), deploy `/home2/home/narmety_vamshi/rith_wheeltest/m38a/pkg/deploy.yaml` (sha256 `d039fa4b58240d32`)
- manifest v1.9.0 (sha256 `6b2e043c80a10b64`), evaluator fingerprint `df9281d4723904d6` (git ``), mujoco 3.10.0, created 2026-12-05T21:33:41
- contract: OK (all checks pass); command range used: vx -1..+7, vy -0.5..+0.5, wz -1..+1
- scored cases: 101 in the manifest, 101 ran, pass 100, timeout 1; plus 26 / 26 unscored line-hold twins (section 1b) and 22 / 22 bad-day cases (section 1c, scored on their own), 73 / 73 7_plus cases and 188 / 188 8_umang cases (section 1d) and 83 / 83 9_manit cases (section 1e) and 42 / 42 10_dune cases (section 1f) and 839 / 839 11_ownfast cases (section 1g)
- wheel top speed in the core cases: 34 rad/s (--wheel-w); line hold on every straight core case (--line-all), so course departures there measure the line hold, not the policy
- surface: football-pitch handoff v6 (plane + sphere caps, rigid contact), friction dry 0.5 / damp 0.35 / wet 0.2, rolling resistance 0.010 m from the robot MJCF

## 1. Football-field 100 m dash (from standing, no heading assistance)

- **Clean 100 m completions: 26 / 26 run** (nominal turf 1 / 1); 0 not run.
- Finish time, clean nominal runs: min 19.44 / median 19.44 / max 19.44 (n=1) s; all clean runs: min 18.19 / median 19.37 / max 24.77 (n=26) s.
- Finish time of every run that reached 100 m, failed or not (speed only, not a pass): nominal min 19.44 / median 19.44 / max 19.44 (n=1) s; all min 18.19 / median 19.37 / max 24.77 (n=26) s.
- Along-course average speed (100 m / time): min 4.04 / median 5.16 / max 5.50 (n=26) m/s; held 0.5 s: min 4.69 / median 5.81 / max 6.20 (n=26); best 1 s: min 4.70 / median 5.81 / max 6.22 (n=26).
- Lateral drift at the finish |y|: min 0.00 / median 0.03 / max 0.22 (n=26) m (corridor +-2 m).
- Cost of transport (clean runs): min 0.77 / median 0.95 / max 1.05 (n=26). Convention: CoT = E / (m_total g d), E = sum over joints of |tau_applied x joint speed| at the 2 kHz physics rate (braking counted as cost, no motor / driver / battery losses), m_total includes any payload, d = path length from the command onset. Hardware CoT will come from battery power, so absolute values differ.

| case | outcome | first failure (any type) | finish s | avg m/s | held 0.5 s | best 1 s | lateral m | nose dive deg | CoT | concerns |
|---|---|---|---|---|---|---|---|---|---|---|
| FB-NOM-s01 | pass |  | 19.44 | 5.14 | 5.85 | 5.85 | -0.03 | 0.0 | 0.94 | 2 |
| FB-MU020-s01 | pass |  | 21.44 | 4.66 | 5.41 | 5.41 | -0.22 | 0.0 | 1.03 | 2 |
| FB-MU035-s01 | pass |  | 19.78 | 5.05 | 5.71 | 5.73 | -0.10 | 0.0 | 0.96 | 2 |
| FB-MU080-s01 | pass |  | 19.23 | 5.20 | 5.86 | 5.85 | -0.05 | 0.0 | 0.94 | 3 |
| FB-RR006-s01 | pass |  | 18.19 | 5.50 | 6.20 | 6.22 | 0.00 | 0.0 | 0.90 | 3 |
| FB-RR015-s01 | pass |  | 20.95 | 4.77 | 5.33 | 5.35 | 0.01 | 0.0 | 1.01 | 2 |
| FB-EVEN10-s01 | pass |  | 19.15 | 5.22 | 5.91 | 5.91 | -0.06 | 0.0 | 0.94 | 2 |
| FB-EVEN35-s01 | pass |  | 20.17 | 4.96 | 5.56 | 5.59 | -0.11 | 0.0 | 0.96 | 3 |
| FB-UNEVEN-s01 | pass |  | 19.85 | 5.04 | 5.76 | 5.79 | -0.04 | 0.0 | 0.95 | 2 |
| FB-MUSTRIP-s01 | pass |  | 19.65 | 5.09 | 5.77 | 5.77 | 0.02 | 0.0 | 0.95 | 3 |
| FB-SPLIT-L-s01 | pass |  | 19.29 | 5.18 | 5.82 | 5.83 | -0.00 | 0.0 | 0.95 | 2 |
| FB-MURAND-s01 | pass |  | 19.58 | 5.11 | 5.80 | 5.80 | -0.06 | 0.0 | 0.95 | 2 |
| FB-LAUNCHRAMP-s01 | pass |  | 19.55 | 5.11 | 5.83 | 5.84 | -0.04 | 0.6 | 0.94 | 2 |
| S2H-A-NOISE | pass |  | 18.92 | 5.29 | 5.83 | 5.86 | 0.02 | 0.0 | 0.94 | 2 |
| S2H-A-ENC | pass |  | 19.17 | 5.22 | 5.86 | 5.87 | 0.00 | 0.0 | 0.94 | 3 |
| S2H-A-IMU | pass |  | 19.02 | 5.26 | 5.86 | 5.86 | -0.03 | 0.0 | 0.94 | 3 |
| S2H-A-D10 | pass |  | 19.06 | 5.25 | 5.77 | 5.78 | -0.00 | 0.0 | 0.99 | 3 |
| S2H-A-D20 | pass |  | 19.87 | 5.03 | 5.47 | 5.49 | -0.14 | 0.0 | 1.05 | 3 |
| S2H-A-DOU | pass |  | 19.24 | 5.20 | 5.74 | 5.78 | -0.02 | 0.0 | 0.99 | 3 |
| S2H-A-MFGI5 | pass |  | 19.27 | 5.19 | 5.86 | 5.86 | 0.02 | 0.0 | 0.94 | 2 |
| S2H-A-MFGA5 | pass |  | 18.97 | 5.27 | 5.85 | 5.86 | -0.04 | 0.0 | 0.94 | 2 |
| S2H-A-MFGA2 | pass |  | 19.04 | 5.25 | 5.90 | 5.92 | 0.01 | 0.0 | 0.94 | 3 |
| CMB-DASH-UNEVEN-DOU | pass |  | 19.66 | 5.09 | 5.76 | 5.78 | 0.03 | 0.0 | 0.99 | 3 |
| CMB-DASH-WET-PAY | pass |  | 24.77 | 4.04 | 4.69 | 4.70 | -0.20 | -0.0 | 0.77 | 2 |
| CMB-DASH-D20-NOISE | pass |  | 19.78 | 5.06 | 5.43 | 5.48 | 0.00 | 0.1 | 1.05 | 2 |
| CMB-DASH-MFGA5-ENC | pass |  | 18.97 | 5.27 | 5.83 | 5.85 | -0.02 | 0.0 | 0.95 | 3 |

Dedicated braking and yaw-at-speed cases on the pitch:

| case | outcome | first failure | stop dist m | stop time s | peak pitch deg | yaw err rms | roll peak deg |
|---|---|---|---|---|---|---|---|
| FB-BRAKE-s01 | pass |  | 4.04 | 1.48 | 4.4 | 0.19 | 4.8 |
| FB-YAW-L-s01 | pass |  | - | - | - | 0.22 | 6.5 |
| FB-YAW-R-s01 | pass |  | - | - | - | 0.21 | -6.2 |

## 1b. The same 100 m dashes with line hold (unscored, driver stand-in)

Identical runs, except that a yaw command steers the robot back to the centre line from its true position and heading. The hidden sim has no such controller; on the real run the driver does this job.

- **Clean completions: 26 / 26** (nominal turf 1 / 1); outcomes: pass 26.
- Finish time, nominal: min 19.44 / median 19.44 / max 19.44 (n=1) s; all: min 18.19 / median 19.37 / max 24.77 (n=26) s. Held 0.5 s, nominal: min 5.85 / median 5.85 / max 5.85 (n=1) m/s.
- Peak lateral error: min 0.06 / median 0.12 / max 0.24 (n=26) m.

| case | outcome: hold off -> line | finish s: off -> line | peak lateral m: off -> line | first failure with line hold |
|---|---|---|---|---|
| FB-NOM-s01 | pass -> pass | 19.44 -> 19.44 | 0.14 -> 0.14 |  |
| FB-MU020-s01 | pass -> pass | 21.44 -> 21.44 | 0.22 -> 0.22 |  |
| FB-MU035-s01 | pass -> pass | 19.78 -> 19.78 | 0.12 -> 0.12 |  |
| FB-MU080-s01 | pass -> pass | 19.23 -> 19.23 | 0.08 -> 0.08 |  |
| FB-RR006-s01 | pass -> pass | 18.19 -> 18.19 | 0.11 -> 0.11 |  |
| FB-RR015-s01 | pass -> pass | 20.95 -> 20.95 | 0.12 -> 0.12 |  |
| FB-EVEN10-s01 | pass -> pass | 19.15 -> 19.15 | 0.06 -> 0.06 |  |
| FB-EVEN35-s01 | pass -> pass | 20.17 -> 20.17 | 0.14 -> 0.14 |  |
| FB-UNEVEN-s01 | pass -> pass | 19.85 -> 19.85 | 0.14 -> 0.14 |  |
| FB-MUSTRIP-s01 | pass -> pass | 19.65 -> 19.65 | 0.14 -> 0.14 |  |
| FB-SPLIT-L-s01 | pass -> pass | 19.29 -> 19.29 | 0.12 -> 0.12 |  |
| FB-MURAND-s01 | pass -> pass | 19.58 -> 19.58 | 0.13 -> 0.13 |  |
| FB-LAUNCHRAMP-s01 | pass -> pass | 19.55 -> 19.55 | 0.10 -> 0.10 |  |
| S2H-A-NOISE | pass -> pass | 18.92 -> 18.92 | 0.08 -> 0.08 |  |
| S2H-A-ENC | pass -> pass | 19.17 -> 19.17 | 0.11 -> 0.11 |  |
| S2H-A-IMU | pass -> pass | 19.02 -> 19.02 | 0.08 -> 0.08 |  |
| S2H-A-D10 | pass -> pass | 19.06 -> 19.06 | 0.08 -> 0.08 |  |
| S2H-A-D20 | pass -> pass | 19.87 -> 19.87 | 0.20 -> 0.20 |  |
| S2H-A-DOU | pass -> pass | 19.24 -> 19.24 | 0.10 -> 0.10 |  |
| S2H-A-MFGI5 | pass -> pass | 19.27 -> 19.27 | 0.06 -> 0.06 |  |
| S2H-A-MFGA5 | pass -> pass | 18.97 -> 18.97 | 0.07 -> 0.07 |  |
| S2H-A-MFGA2 | pass -> pass | 19.04 -> 19.04 | 0.11 -> 0.11 |  |
| CMB-DASH-UNEVEN-DOU | pass -> pass | 19.66 -> 19.66 | 0.14 -> 0.14 |  |
| CMB-DASH-WET-PAY | pass -> pass | 24.77 -> 24.77 | 0.24 -> 0.24 |  |
| CMB-DASH-D20-NOISE | pass -> pass | 19.78 -> 19.78 | 0.15 -> 0.15 |  |
| CMB-DASH-MFGA5-ENC | pass -> pass | 18.97 -> 18.97 | 0.09 -> 0.09 |  |

## 1c. Bad day: every sim-to-hardware gap pushed past its expected level (line hold = driver, judge's wheel)

- **Bad-day score: 22 / 22 clean finishes**; hard failures (fall / self-contact) 0; outcomes: pass 22.
- Reference (BAD-REF, W 34, nominal pitch): seed 1: 19.44 s (pass), seed 2: 19.44 s (pass).
- Lost s = finish time minus BAD-REF on the same seed, averaged over the seeds that reached 100 m. A run that never reached 100 m has no time; its outcome says why.

| setting | gap | stress | clean | outcomes | finish s | lost s | avg m/s | best 1 s | first failure |
|---|---|---|---|---|---|---|---|---|---|
| NOISE2 | robot shake | observation noise x2 | 1/1 | pass 1 | 19.30 | -0.14 | 5.18 | 5.81 |  |
| NOISE3 | robot shake | observation noise x3 | 1/1 | pass 1 | 19.57 | +0.13 | 5.11 | 5.76 |  |
| VIB03 | robot shake | IMU vibration 0.3 rad/s | 1/1 | pass 1 | 19.32 | -0.12 | 5.18 | 5.77 |  |
| VIB06 | robot shake | IMU vibration 0.6 rad/s | 1/1 | pass 1 | 21.16 | +1.72 | 4.73 | 5.64 |  |
| RR020 | grass drag | rolling 0.020 m (2.0x) | 1/1 | pass 1 | 22.56 | +3.11 | 4.43 | 4.94 |  |
| RR025 | grass drag | rolling 0.025 m (2.5x) | 1/1 | pass 1 | 24.18 | +4.74 | 4.14 | 4.56 |  |
| RR030 | grass drag | rolling 0.030 m (3.0x) | 1/1 | pass 1 | 26.38 | +6.94 | 3.79 | 4.18 |  |
| W33 | weak wheels / battery sag | wheel top speed W 33 rad/s | 1/1 | pass 1 | 19.59 | +0.14 | 5.11 | 5.74 |  |
| W30 | weak wheels / battery sag | wheel top speed W 30 rad/s | 1/1 | pass 1 | 20.47 | +1.03 | 4.89 | 5.54 |  |
| D30 | delay | actuation delay 30 ms | 1/1 | pass 1 | 21.70 | +2.25 | 4.61 | 5.11 |  |
| RADP5 | wrong speed estimate | wheel radius +5 % | 1/1 | pass 1 | 18.71 | -0.73 | 5.34 | 6.02 |  |
| RADM5 | wrong speed estimate | wheel radius -5 % | 1/1 | pass 1 | 19.74 | +0.29 | 5.07 | 5.69 |  |
| MU030 | wet grass | friction 0.30 | 1/1 | pass 1 | 19.97 | +0.53 | 5.01 | 5.71 |  |
| HEAT85 | hot motors | leg torque -15 % | 1/1 | pass 1 | 19.71 | +0.26 | 5.07 | 5.71 |  |
| HEAT75 | hot motors | leg torque -25 % | 1/1 | pass 1 | 20.18 | +0.74 | 4.96 | 5.53 |  |
| CMB-GRASS | combined | long damp grass + rolling 0.020 m + W 31 | 1/1 | pass 1 | 24.19 | +4.74 | 4.13 | 4.62 |  |
| CMB-ROBOT | combined | delay 30 ms + noise x2 + vibration 0.3 + legs -15 % | 1/1 | pass 1 | 22.91 | +3.46 | 4.37 | 4.95 |  |
| CMB-WETHOT | combined | friction 0.30 + legs -15 % + delay 20 ms + noise x2 | 1/1 | pass 1 | 22.17 | +2.73 | 4.51 | 5.06 |  |
| CMB-UNEVEN | combined | worn pitch + 5 cm bumps + W 33 + delay 20 ms + vibration 0.3 | 1/1 | pass 1 | 20.94 | +1.50 | 4.77 | 5.32 |  |
| CMB-PUSH | combined | 250 N push at 8 s + W 33 + delay 20 ms + rolling 0.015 m | 1/1 | pass 1 | 21.65 | +2.21 | 4.62 | 5.07 |  |
| CMB-PAY | combined | 10 kg centred + W 33 + delay 20 ms + rolling 0.015 m | 1/1 | pass 1 | 24.59 | +5.15 | 4.07 | 4.51 |  |
| CMB-WORST | combined | everything: W 30 + rolling 0.020 + friction 0.35 + delay 30 + noise x2 + vibration 0.3 + legs -15 % + radius -3 % | 1/1 | pass 1 | 29.38 | +9.94 | 3.40 | 3.92 |  |

Most dangerous first (hard failures, then failed runs, then time lost):

1. **CMB-WORST** (combined: everything: W 30 + rolling 0.020 + friction 0.35 + delay 30 + noise x2 + vibration 0.3 + legs -15 % + radius -3 %): 0 hard failures, 0 failed runs, +9.94 s against the reference
2. **RR030** (grass drag: rolling 0.030 m (3.0x)): 0 hard failures, 0 failed runs, +6.94 s against the reference
3. **CMB-PAY** (combined: 10 kg centred + W 33 + delay 20 ms + rolling 0.015 m): 0 hard failures, 0 failed runs, +5.15 s against the reference
4. **CMB-GRASS** (combined: long damp grass + rolling 0.020 m + W 31): 0 hard failures, 0 failed runs, +4.74 s against the reference
5. **RR025** (grass drag: rolling 0.025 m (2.5x)): 0 hard failures, 0 failed runs, +4.74 s against the reference
6. **CMB-ROBOT** (combined: delay 30 ms + noise x2 + vibration 0.3 + legs -15 %): 0 hard failures, 0 failed runs, +3.46 s against the reference
7. **RR020** (grass drag: rolling 0.020 m (2.0x)): 0 hard failures, 0 failed runs, +3.11 s against the reference
8. **CMB-WETHOT** (combined: friction 0.30 + legs -15 % + delay 20 ms + noise x2): 0 hard failures, 0 failed runs, +2.73 s against the reference
9. **D30** (delay: actuation delay 30 ms): 0 hard failures, 0 failed runs, +2.25 s against the reference
10. **CMB-PUSH** (combined: 250 N push at 8 s + W 33 + delay 20 ms + rolling 0.015 m): 0 hard failures, 0 failed runs, +2.21 s against the reference

| gap | settings | hard failures | failed runs | worst time lost s |
|---|---|---|---|---|
| robot shake | 4 | 0 | 0 | +1.72 |
| grass drag | 3 | 0 | 0 | +6.94 |
| weak wheels / battery sag | 2 | 0 | 0 | +1.03 |
| delay | 1 | 0 | 0 | +2.25 |
| wrong speed estimate | 2 | 0 | 0 | +0.29 |
| wet grass | 1 | 0 | 0 | +0.53 |
| hot motors | 2 | 0 | 0 | +0.74 |
| combined | 7 | 0 | 0 | +9.94 |

## 1d. Umang's pre-hardware evaluation (8_umang, m40_sim.py, 188 cases)

- **8_umang score: 178 / 188 pass** (188 in the manifest); hard failures (fall / self-contact) 7; outcomes: fall 1, pass 178, self_contact 6, timeout 3.
- Pass = m40_sim.py ok: no fall (70 deg, trunk contact, z < 0.12 m), no self-contact, distance runs reach their distance within 60 s. Wheel W 34 unless the cell sets it; measured leg curve, mirrored braking.

| family | cases | ran | pass | fall | self-contact | timeout | errors |
|---|---|---|---|---|---|---|---|
| video | 11 | 11 | 11 | 0 | 0 | 0 | 0 |
| track | 15 | 15 | 15 | 0 | 0 | 0 | 0 |
| terrain | 43 | 43 | 39 | 0 | 1 | 3 | 0 |
| slope | 19 | 19 | 19 | 0 | 0 | 0 | 0 |
| friction | 8 | 8 | 8 | 0 | 0 | 0 | 0 |
| s2r | 19 | 19 | 19 | 0 | 0 | 0 | 0 |
| hw | 73 | 73 | 67 | 1 | 5 | 0 | 0 |

Failed cases (10):

| case | outcome | first failure | 100 m s | peak m/s |
|---|---|---|---|---|
| U-t_blocks10_c7-s0 | self_contact | self_contact @ 2.6 s RL_wheel_collision|RR_wheel_collision | - | 3.32 |
| U-t_bars10_c3-s0 | timeout | timeout @ 30.0 s 56.3 m of 60 m | - | 2.61 |
| U-t_bars10_c6-s0 | timeout | timeout @ 30.0 s 59.0 m of 60 m | - | 2.94 |
| U-t_bars10_c7-s0 | timeout | timeout @ 30.0 s 57.2 m of 60 m | - | 2.86 |
| U-hw_ploss5-s0 | self_contact | self_contact @ 13.0 s FR_wheel_collision|RR_wheel_collision | 19.00 | 5.87 |
| U-hw_ploss10-s0 | self_contact | self_contact @ 7.3 s FL_wheel_collision|RL_wheel_collision | 19.36 | 5.80 |
| U-hw_ploss35-s0 | self_contact | self_contact @ 6.2 s FL_wheel_collision|RL_wheel_collision | 21.60 | 5.41 |
| U-hw_burst0.2-s0 | fall | fall @ 8.5 s tilt70 | - | 5.87 |
| U-hw_burst0.5-s0 | self_contact | self_contact @ 8.3 s FL_wheel_collision|RL_wheel_collision | - | 5.87 |
| U-hw_fall0.4_stand-s0 | self_contact | self_contact @ 0.4 s FR_calf_collision3|FR_hip_collision | - | 0.11 |

## 1e. Manit's Blade Runner (9_manit, his evaluators and judge, 83 cases)

- **9_manit score: 82 / 83 pass** (83 in the manifest): scenario sweep A-G 50 / 51, new runs I-O 32 / 32; hard failures (fall / self-contact) 0; outcomes: pass 82, timeout 1.
- Pass = his judge: no fall, distance / duration completed, no self-contact; I-O also at rest after a stop and the stance held. Wheel: deploy_wd34 values (loaded 34 rad/s); measured leg curve, braking flipped.

| group | what | cases | ran | pass | failed |
|---|---|---|---|---|---|
| A | dash | 2 | 2 | 2 | - |
| B | control | 9 | 9 | 9 | - |
| C | payload | 7 | 7 | 7 | - |
| D | pushes | 11 | 11 | 11 | - |
| E | terrain | 6 | 6 | 5 | M-E-bars_10cm-s0 |
| F | friction | 7 | 7 | 7 | - |
| G | sim-to-real | 9 | 9 | 9 | - |
| I | standing / zero calibration | 4 | 4 | 4 | - |
| J | ground types | 2 | 2 | 2 | - |
| K | inclines and plateaus | 10 | 10 | 10 | - |
| L | ridges | 3 | 3 | 3 | - |
| M | wet and ice | 5 | 5 | 5 | - |
| N | braking | 5 | 5 | 5 | - |
| O | extra robustness | 3 | 3 | 3 | - |

Failed cases (1):

| case | outcome | his reason | dist m | dash s |
|---|---|---|---|---|
| M-E-bars_10cm-s0 | timeout | not completed (duration) | 99.3 | - |

## 1f. Manit's DUNE speed ladder and field dashes (10_dune, 42 cases; launch check on the ladder runs)

- **10_dune score: 40 / 42 pass** (42 in the manifest); hard failures (fall / self-contact) 2; outcomes: fall 1, pass 40, self_contact 1.
- Ladder: no fall, no self-collision, no trunk contact. Field: no fall / self-collision / trunk contact and 100 m reached.

| part | cases | ran | pass | not covered | failed |
|---|---|---|---|---|---|
| ladder | 34 | 34 | 32 | 0 | DL-corner10-v-1, DL-corner10-v7 |
| field | 8 | 8 | 8 | 0 | - |

Failed cases (2):

| case | outcome | reason |
|---|---|---|
| DL-corner10-v-1 | fall | roll |
| DL-corner10-v7 | self_contact | 0.01 s |

Launch check (DUNE part 3, diagnostic, not counted): 3 / 27 forward ladder runs within 2.5 cm drop / 3 deg pitch, worst drop 2.2 cm; over: DL-flat-v2, DL-flat-v3, DL-flat-v4, DL-flat-v5, DL-flat-v6, DL-flat-v7, DL-corner10-v2, DL-corner10-v3, DL-corner10-v4, DL-corner10-v5, DL-corner10-v6, DL-corner10-v7, DL-uneven-v2, DL-uneven-v3, DL-uneven-v4, DL-uneven-v5, DL-uneven-v6, DL-uneven-v7, DL-lateralL-v1, DL-lateralR-v1, DL-lateralL-v2, DL-lateralR-v2, DL-lateralL-v3, DL-lateralR-v3.

### DUNE policy checks (dune_report.py; one verdict per policy, not counted in the cases): **FAIL**

Over the 35 / 35 ladder runs and 9 / 9 field runs that finished. Any FAIL disqualifies in DUNE.

| check | verdict | detail |
|---|---|---|
| joint stops | FAIL | 21 / 44 runs past a stop, worst 0.17 rad |
| sustained peak | PASS | longest high-current stretch at the limit 0.06 s (<= 2.0 s) |
| heat (assumed ratings) | FAIL | worst 1.17 (continuous 45 % of peak, 30 s) |

Joint stops: 8 of the runs past a stop are field runs; fast field runs spend 17.7 % of the time past a stop; knee above its zero-torque speed (12.17 rad/s) 23.8 % of fast field runs.

Derating on the flat 100 m field dash (worst motor of each kind; heat uses ASSUMED ratings: continuous 45 % of peak, 30 s time constant, start half-warm):

| joint | RMS N.m | at limit | high-current | longest peak s | heat |
|---|---|---|---|---|---|
| hip | 5.2 | 0 % | 0 % | 0.00 | 0.50 |
| thigh | 24.0 | 15 % | 15 % | 0.06 | 1.17 |
| knee | 20.0 | 45 % | 0 % | 0.02 | 0.50 |
| wheel | 2.7 | 98 % | 0 % | 0.00 | 0.50 |

## 1g. rl_ownfast eval_critic battery (11_ownfast, 839 cases)

- **11_ownfast score: 798 / 839 pass** (839 in the manifest); hard failures (fall / self-contact) 35; outcomes: body_contact 6, fall 21, pass 798, self_contact 14.
- Pass = no fall, no self-collision, no body contact, run completed. Measured leg curve, flip braking law, training-level sensor noise; wheel plant as each case sets it.

| battery | cases | ran | pass | fall | self-contact | body contact | stall / timeout | errors |
|---|---|---|---|---|---|---|---|---|
| limits | 482 | 482 | 468 | 5 | 6 | 3 | 0 | 0 |
| gate | 125 | 125 | 117 | 6 | 1 | 1 | 0 | 0 |
| sim2real | 130 | 130 | 120 | 7 | 2 | 1 | 0 | 0 |
| grass | 36 | 36 | 36 | 0 | 0 | 0 | 0 | 0 |
| slope | 66 | 66 | 57 | 3 | 5 | 1 | 0 | 0 |

Failed cases (41):

| case | outcome | first failure | 100 m s |
|---|---|---|---|
| O-limits-rev7_D33_l0_s0 | fall | fall pitch | - |
| O-limits-kp1.4_D33_l20_s0 | self_contact | self_contact 0.01 s [FR_calf_collision3 | FR_hip_collision] | 21.07 |
| O-limits-uneven0.06_v7_D33_s0 | self_contact | self_contact 0.02 s [FR_wheel_collision | RR_wheel_collision] | 21.02 |
| O-limits-uneven0.08_v5_D33_s0 | body_contact | body_contact 0.02 s | 18.11 |
| O-limits-uneven0.1_v5_D33_s0 | self_contact | self_contact 0.03 s [FR_wheel_collision | RR_wheel_collision, RL_calf_collision3 | RL_hip_collision] | 24.17 |
| O-limits-uneven0.1_v7_D33_s0 | fall | fall pitch | - |
| O-limits-blocks0.08_D33_s0 | body_contact | body_contact 0.01 s | 13.39 |
| O-limits-blocks0.1_D33_s0 | self_contact | self_contact 0.01 s [FR_wheel_collision | RR_wheel_collision] | 15.64 |
| O-limits-slope25_v4_D33_s0 | fall | fall base_contact | - |
| O-limits-kp1.4_N35_l0_s0 | self_contact | self_contact 0.01 s [RR_calf_collision3 | RR_hip_collision] | 17.28 |
| O-limits-rev7_N35_l0_s0 | fall | fall pitch | - |
| O-limits-blocks0.1_N35_s0 | body_contact | body_contact 0.40 s | 17.08 |
| O-limits-mc011 | fall | fall roll [FL_calf_collision3 | FL_hip_collision, FR_thigh_collision1 | trunk_front_right_collision, RL_wheel_collision | RR_wheel_collision] | - |
| O-limits-mc012 | self_contact | self_contact 0.01 s [RL_calf_collision3 | RL_hip_collision] | 22.96 |
| O-gate-blocks10_s0 | body_contact | body_contact 0.97 s | 46.40 |
| O-gate-mixed_s0 | self_contact | self_contact 0.01 s [FR_wheel_collision | RR_wheel_collision] | 39.28 |
| O-gate-stop_c_pp_v3 | fall | fall pitch | - |
| O-gate-stop_c_pp_v5 | fall | fall pitch | - |
| O-gate-stop_c_pp_v7 | fall | fall pitch | - |
| O-gate-stop_c_pm_v3 | fall | fall pitch | - |
| O-gate-stop_c_pm_v5 | fall | fall pitch | - |
| O-gate-stop_c_pm_v7 | fall | fall pitch | - |
| O-sim2real-w_D33_stop5_10kg | fall | fall pitch | - |
| O-sim2real-w_D33_turn4_10kg | fall | fall roll | - |
| O-sim2real-w_D35_stop5_10kg | fall | fall pitch | - |
| O-sim2real-legpush_FL_calf_link_v3.5_az270 | self_contact | self_contact 0.04 s [FL_calf_collision3 | FR_calf_collision3, FL_thigh_collision1 | trunk_front_left_collision, FL_wheel_collision | FR_calf_collision3, FL_wheel_collision | FR_wheel_collision] | 9.81 |
| O-sim2real-legpush_FL_calf_link_v7_az90 | body_contact | body_contact 0.00 s | 19.60 |
| O-sim2real-legpush_FL_calf_link_v7_az270 | fall | fall roll [FL_calf_collision2 | FR_wheel_collision, FL_wheel_collision | FR_wheel_collision] | - |
| O-sim2real-legpush_RR_calf_link_v3.5_az90 | fall | fall roll [RL_calf_collision2 | RR_calf_collision3, RL_calf_collision3 | RR_calf_collision3, RL_calf_collision3 | RR_wheel_collision, RL_wheel_collision | RR_calf_collision3] | - |
| O-sim2real-legpush_RR_calf_link_v3.5_az270 | fall | fall roll [FR_thigh_collision1 | trunk_front_right_collision, FR_thigh_collision2 | trunk_front_right_collision] | - |
| O-sim2real-legpush_RR_calf_link_v7_az90 | fall | fall roll [RL_wheel_collision | RR_calf_collision2, RL_wheel_collision | RR_wheel_collision] | - |
| O-sim2real-legpush_RR_calf_link_v7_az270 | self_contact | self_contact 0.12 s [FR_thigh_collision1 | trunk_front_right_collision] | 18.49 |
| O-slope-g20_r10.5_v5_lat15_s0 | body_contact | body_contact 0.01 s | 7.79 |
| O-slope-g20_r10.5_v5_lat20_s0 | self_contact | self_contact 0.03 s [FL_calf_collision3 | FL_hip_collision] | 7.55 |
| O-slope-g25_r10.5_v4_lat20_s0 | self_contact | self_contact 0.03 s [FL_calf_collision3 | FL_hip_collision, FR_calf_collision3 | FR_hip_collision] | 8.98 |
| O-slope-g25_r10.5_v5_lat0_s0 | self_contact | self_contact 0.02 s [FL_calf_collision3 | FL_hip_collision] | 9.54 |
| O-slope-g25_r10.5_v5_lat15_s0 | self_contact | self_contact 0.01 s [FR_calf_collision3 | FR_hip_collision] | 8.80 |
| O-slope-g25_r10.5_v5_lat20_s0 | fall | fall base_contact [FL_calf_collision3 | FL_hip_collision, FR_calf_collision3 | FR_hip_collision] | 8.80 |
| O-slope-stress_10kg_g25_r10.5_v2_s0 | fall | fall base_contact | - |
| O-slope-stress_v6_g20_r10.5_s0 | self_contact | self_contact 0.04 s [FR_calf_collision3 | FR_hip_collision] | 7.71 |
| O-slope-stress_v6_g25_r10.5_s0 | fall | fall base_contact [FR_calf_collision3 | FR_hip_collision] | - |

## 1h. Hard-constraint total (1348 cases)

v1.9.0: one case per physical condition, out-of-scope conditions removed (manifest removed_similar / removed_out_of_scope); --include-similar / --include-out-of-scope run them.

Core cases ran with wheel W 34, line hold on straight cases (the 289 baseline uses --wheel-w 34 --line-all). Not-run cases count as not passed.

| set | pass | ran | cases |
|---|---|---|---|
| core | 100 | 101 | 101 |
| bad day | 22 | 22 | 22 |
| 7_plus | 69 | 73 | 73 |
| 8_umang | 178 | 188 | 188 |
| 9_manit | 82 | 83 | 83 |
| 10_dune | 40 | 42 | 42 |
| 11_ownfast | 798 | 839 | 839 |
| **total** | **1289** | 1348 | 1348 |

## 2. Hard failures and errors (falls, self-contact, simulator / configuration)

None among the cases that ran.


## 3. Results by group

| group | cases | ran | pass | fall | self-contact | stall | departure | timeout | errors | not covered | not run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1_dash | 16 | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2_command | 30 | 30 | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3_terrain_payload_push | 21 | 21 | 20 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| 4_sim2hw | 19 | 19 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 5_combined | 15 | 15 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

| case | outcome | first failure | vx / vy / yaw err rms | roll / pitch peak deg (no push) | stop m | push recover s | concerns |
|---|---|---|---|---|---|---|---|
| FB-BRAKE-s01 | pass |  | 1.43 / 0.07 / 0.19 | 4.8 / 4.4 | 4.04 | - | vx error rms 1.43 > 0.70 m/s; joint-stop margin -0.146 rad (RL_calf_joint, PAST the stop); a leg joint spends 9% of the run above its no-load speed (zero torque) |
| FB-YAW-L-s01 | pass |  | 1.81 / 0.08 / 0.22 | 6.5 / 4.0 | - | - | vx error rms 1.81 > 0.70 m/s; yaw error rms 0.22 > 0.15 rad/s; joint-stop margin -0.169 rad (RR_calf_joint, PAST the stop) ... |
| FB-YAW-R-s01 | pass |  | 1.80 / 0.07 / 0.21 | 6.2 / 3.5 | - | - | vx error rms 1.80 > 0.70 m/s; yaw error rms 0.21 > 0.15 rad/s; joint-stop margin -0.154 rad (RL_calf_joint, PAST the stop) ... |
| CMD-STAND | pass |  | 0.00 / 0.00 / 0.00 | 0.0 / 3.6 | - | - |  |
| CMD-CREEP-F | pass |  | 0.05 / 0.00 / 0.00 | 0.0 / 3.5 | - | - |  |
| CMD-CREEP-B | pass |  | 0.06 / 0.00 / 0.00 | 0.0 / 3.6 | - | - |  |
| CMD-DEADBAND-LOW | pass |  | 0.04 / 0.00 / 0.03 | 0.3 / 3.5 | - | - |  |
| CMD-DEADBAND-MID | pass |  | 0.12 / 0.03 / 0.15 | 1.0 / 3.5 | - | - |  |
| CMD-V2 | pass |  | 0.01 / 0.00 / 0.00 | 0.0 / 3.5 | - | - |  |
| CMD-V4 | pass |  | 0.17 / 0.05 / 0.21 | 1.2 / 4.3 | - | - | joint-stop margin +0.005 rad (RR_calf_joint) |
| CMD-V6 | pass |  | 0.77 / 0.08 / 0.22 | 3.4 / 3.5 | - | - | vx error rms 0.77 > 0.60 m/s; joint-stop margin -0.125 rad (RL_calf_joint, PAST the stop); a leg joint spends 14% of the run above its no-load speed (zero torque) |
| CMD-REV | pass |  | 0.12 / 0.00 / 0.04 | 0.1 / 3.7 | - | - |  |
| CMD-LAT-L-LOW | pass |  | 0.07 / 0.08 / 0.05 | 6.1 / 3.8 | - | - |  |
| CMD-LAT-R-LOW | pass |  | 0.07 / 0.08 / 0.05 | 6.1 / 3.8 | - | - |  |
| CMD-LAT-L-MAX | pass |  | 0.10 / 0.06 / 0.06 | 8.4 / 5.1 | - | - |  |
| CMD-LAT-R-MAX | pass |  | 0.10 / 0.06 / 0.06 | 8.4 / 5.1 | - | - |  |
| CMD-YAW-L-LOW | pass |  | 0.03 / 0.03 / 0.14 | 1.2 / 3.5 | - | - |  |
| CMD-YAW-R-LOW | pass |  | 0.03 / 0.03 / 0.14 | 1.2 / 3.5 | - | - |  |
| CMD-YAW-L-MAX | pass |  | 0.10 / 0.06 / 0.13 | 2.0 / 3.5 | - | - |  |
| CMD-YAW-R-MAX | pass |  | 0.10 / 0.06 / 0.13 | 2.0 / 3.5 | - | - |  |
| CMD-YAW-L-HIMU | pass |  | 0.10 / 0.07 / 0.15 | 1.9 / 3.5 | - | - | yaw error rms 0.15 > 0.15 rad/s |
| CMD-YAW-R-HIMU | pass |  | 0.10 / 0.07 / 0.15 | 1.9 / 3.5 | - | - | yaw error rms 0.15 > 0.15 rad/s |
| CMD-STOP-2 | pass |  | 0.00 / 0.00 / 0.00 | 0.0 / 3.8 | 0.53 | - |  |
| CMD-STOP-4 | pass |  | 0.17 / 0.04 / 0.16 | 1.8 / 4.3 | 2.06 | - | joint-stop margin +0.005 rad (RR_calf_joint) |
| CMD-FWD-REV | pass |  | 0.13 / 0.02 / 0.09 | 1.7 / 3.5 | - | - | joint-stop margin -0.034 rad (RL_calf_joint, PAST the stop) |
| CMD-MIX-A | pass |  | 0.14 / 0.07 / 0.06 | 5.8 / 3.9 | 0.22 | - |  |
| CMD-MIX-B | pass |  | 0.37 / 0.23 / 0.08 | 4.4 / 3.8 | 0.71 | - | vy error rms 0.23 > 0.15 m/s; joint-stop margin +0.023 rad (RR_calf_joint) |
| CMD-TURN4-R | pass |  | 0.79 / 0.24 / 0.10 | 3.0 / 3.5 | - | - | vx error rms 0.79 > 0.40 m/s; joint-stop margin +0.026 rad (RL_calf_joint) |
| CMD-TURN4-L | pass |  | 0.79 / 0.24 / 0.10 | 3.1 / 3.5 | - | - | vx error rms 0.79 > 0.40 m/s; joint-stop margin +0.019 rad (RR_calf_joint) |
| CMD-HS-STEER-6 | pass |  | 1.85 / 0.20 / 0.18 | 5.4 / 5.1 | - | - | vx error rms 1.85 > 0.60 m/s; yaw error rms 0.18 > 0.15 rad/s; joint-stop margin -0.111 rad (RR_calf_joint, PAST the stop) |
| CMD-HS-STEER-6-MAX | pass |  | 2.11 / 0.22 / 0.22 | 7.0 / 6.6 | - | - | vx error rms 2.11 > 0.60 m/s; yaw error rms 0.22 > 0.15 rad/s; joint-stop margin -0.114 rad (RR_calf_joint, PAST the stop) |
| CMD-HS-LAT-5 | pass |  | 0.63 / 0.21 / 0.21 | 3.3 / 3.5 | - | - | vx error rms 0.63 > 0.50 m/s; vy error rms 0.21 > 0.15 m/s; joint-stop margin -0.044 rad (RL_calf_joint, PAST the stop) |
| CMD-STOPGO | pass |  | 0.33 / 0.03 / 0.14 | 2.0 / 4.3 | 1.90 | - | joint-stop margin +0.005 rad (RR_calf_joint) |
| TER-UNEVEN6-V2-s01 | pass |  | 0.30 / 0.06 / 0.16 | 6.2 / 12.5 | - | - | vx error rms 0.30 > 0.25 m/s; joint-stop margin -0.055 rad (RL_calf_joint, PAST the stop) |
| TER-UNEVEN10-V2-s01 | pass |  | 0.31 / 0.08 / 0.17 | 4.2 / 4.8 | - | - | vx error rms 0.31 > 0.25 m/s; joint-stop margin -0.022 rad (RR_calf_joint, PAST the stop) |
| TER-UNEVEN6-V4-s01 | pass |  | 0.79 / 0.10 / 0.27 | 9.5 / 7.5 | - | - | vx error rms 0.79 > 0.40 m/s; joint-stop margin -0.114 rad (RR_calf_joint, PAST the stop) |
| TER-BAR10-V2 | pass |  | 0.55 / 0.02 / 0.06 | 3.1 / 23.8 | - | - | vx error rms 0.55 > 0.25 m/s; pitch peak 23.8 deg (outside push windows); joint-stop margin -0.032 rad (RR_calf_joint, PAST the stop) ... |
| TER-BAR5-V4 | pass |  | 0.36 / 0.07 / 0.21 | 7.3 / 4.8 | - | - | joint-stop margin -0.103 rad (RR_calf_joint, PAST the stop) |
| TER-HALFBLOCK8-L-V2 | pass |  | 0.11 / 0.03 / 0.15 | 2.5 / 5.0 | - | - | joint-stop margin +0.005 rad (RL_calf_joint); body height varies 0.119 m in steady motion |
| SLP-UP10-V4 | pass |  | 0.80 / 0.05 / 0.19 | 2.9 / 8.0 | - | - | vx error rms 0.80 > 0.40 m/s; joint-stop margin +0.003 rad (RR_calf_joint) |
| SLP-UP15-V2 | pass |  | 0.65 / 0.00 / 0.00 | 0.1 / 13.8 | - | - | vx error rms 0.65 > 0.25 m/s; joint-stop margin +0.035 rad (RR_calf_joint) |
| SLP-UP25-V2 | timeout | timeout @ 20.0 | 1.85 / 0.00 / 0.00 | 0.1 / 22.7 | - | - | vx error rms 1.85 > 0.25 m/s; joint-stop margin -0.019 rad (RR_calf_joint, PAST the stop) |
| SLP-STOP15 | pass |  | 0.33 / 0.00 / 0.00 | 0.0 / 13.0 | 0.30 | - | vx error rms 0.33 > 0.25 m/s; joint-stop margin +0.035 rad (RR_calf_joint) |
| PAY-C-V4 | pass |  | 0.24 / 0.03 / 0.28 | 1.3 / 4.6 | - | - | joint-stop margin -0.049 rad (RL_calf_joint, PAST the stop) |
| PAY-FR-V4 | pass |  | 0.24 / 0.24 / 0.32 | 11.4 / 7.5 | - | - | joint-stop margin -0.039 rad (RL_calf_joint, PAST the stop) |
| PAY-FL-V4 | pass |  | 0.24 / 0.24 / 0.32 | 11.5 / 7.5 | - | - | joint-stop margin -0.033 rad (RR_calf_joint, PAST the stop) |
| PAY-HIGH-STOP4 | pass |  | 0.27 / 0.03 / 0.22 | 3.7 / 6.7 | 2.05 | - | joint-stop margin -0.048 rad (RL_calf_joint, PAST the stop) |
| PAY-FRONT-STOP4 | pass |  | 0.18 / 0.04 / 0.11 | 3.2 / 9.7 | 2.43 | - | joint-stop margin -0.050 rad (RL_calf_joint, PAST the stop) |
| PSH-STAND-L | pass |  | 0.02 / 0.08 / 0.05 | 0.7 / 3.9 | - | 0.68 |  |
| PSH-STAND-R | pass |  | 0.02 / 0.08 / 0.05 | 0.7 / 3.9 | - | 0.68 |  |
| PSH-ACCEL-R | pass |  | 0.18 / 0.06 / 0.21 | 1.3 / 3.5 | - | 0.02 |  |
| PSH-CRUISE-L-V6 | pass |  | 0.96 / 0.14 / 0.24 | 6.2 / 3.5 | - | - | vx error rms 0.96 > 0.60 m/s; push at 8.0 s (left): not recovered within 2.0 s; joint-stop margin -0.124 rad (RL_calf_joint, PAST the stop) ... |
| PSH-TURN-R4-OUT | pass |  | 0.81 / 0.27 / 0.15 | 3.0 / 3.5 | - | 0.10 | vx error rms 0.81 > 0.40 m/s; yaw error rms 0.15 > 0.15 rad/s; joint-stop margin +0.026 rad (RL_calf_joint) |
| PSH-STOP-L | pass |  | 0.17 / 0.04 / 0.19 | 1.8 / 4.3 | 2.46 | 0.26 | joint-stop margin +0.005 rad (RR_calf_joint) |
| S2H-B-NOM | pass |  | 0.42 / 0.13 / 0.15 | 2.2 / 4.3 | 2.04 | - | vx error rms 0.42 > 0.40 m/s; joint-stop margin +0.002 rad (RR_calf_joint) |
| S2H-B-NOISE | pass |  | 0.40 / 0.14 / 0.15 | 2.4 / 4.0 | 2.04 | - | vx error rms 0.40 > 0.40 m/s; yaw error rms 0.15 > 0.15 rad/s; joint-stop margin +0.021 rad (RL_calf_joint) |
| S2H-B-ENC | pass |  | 0.40 / 0.12 / 0.15 | 2.2 / 3.8 | 2.03 | - | yaw error rms 0.15 > 0.15 rad/s; joint-stop margin +0.039 rad (RR_calf_joint) |
| S2H-B-IMU | pass |  | 0.42 / 0.13 / 0.15 | 2.3 / 3.6 | 2.00 | - | vx error rms 0.42 > 0.40 m/s |
| S2H-B-D10 | pass |  | 0.37 / 0.15 / 0.15 | 2.1 / 4.0 | 2.18 | - | yaw error rms 0.15 > 0.15 rad/s; joint-stop margin -0.008 rad (RR_calf_joint, PAST the stop) |
| S2H-B-D20 | pass |  | 0.28 / 0.17 / 0.16 | 3.1 / 4.1 | 2.27 | - | yaw error rms 0.16 > 0.15 rad/s; joint-stop margin -0.023 rad (RL_calf_joint, PAST the stop) |
| S2H-B-DOU | pass |  | 0.37 / 0.15 / 0.15 | 2.6 / 4.3 | 2.19 | - | yaw error rms 0.15 > 0.15 rad/s; joint-stop margin -0.018 rad (RR_calf_joint, PAST the stop) |
| S2H-B-MFGI5 | pass |  | 0.42 / 0.13 / 0.15 | 2.2 / 4.4 | 2.03 | - | vx error rms 0.42 > 0.40 m/s; joint-stop margin -0.002 rad (RR_calf_joint, PAST the stop) |
| S2H-B-MFGA5 | pass |  | 0.41 / 0.13 / 0.16 | 2.4 / 3.7 | 1.99 | - | vx error rms 0.41 > 0.40 m/s; yaw error rms 0.16 > 0.15 rad/s; joint-stop margin +0.019 rad (RL_calf_joint) |
| S2H-B-MFGI2 | pass |  | 0.41 / 0.13 / 0.15 | 2.8 / 4.3 | 2.04 | - | vx error rms 0.41 > 0.40 m/s; joint-stop margin +0.006 rad (RL_calf_joint) |
| CMB-MIXLOW-MU-COM | pass |  | 0.15 / 0.10 / 0.11 | 7.9 / 9.4 | 0.27 | - | joint-stop margin -0.042 rad (RR_calf_joint, PAST the stop) |
| CMB-MIXMOD-MU-COM | pass |  | 0.52 / 0.34 / 0.11 | 7.8 / 7.2 | 0.89 | - | vx error rms 0.52 > 0.40 m/s; vy error rms 0.34 > 0.15 m/s; joint-stop margin -0.049 rad (RR_calf_joint, PAST the stop) |
| CMB-MIXMOD-MU-COM-M | pass |  | 0.52 / 0.34 / 0.11 | 7.7 / 7.2 | 0.88 | - | vx error rms 0.52 > 0.40 m/s; vy error rms 0.34 > 0.15 m/s; joint-stop margin -0.047 rad (RL_calf_joint, PAST the stop) |
| CMB-FRLOAD-RTURN-PUSH | pass |  | 0.54 / 0.42 / 0.19 | 9.9 / 5.3 | - | 0.02 | vx error rms 0.54 > 0.40 m/s; yaw error rms 0.19 > 0.15 rad/s; joint-stop margin -0.029 rad (RL_calf_joint, PAST the stop) |
| CMB-FLLOAD-LTURN-PUSH | pass |  | 0.54 / 0.42 / 0.19 | 9.8 / 5.5 | - | 0.02 | vx error rms 0.54 > 0.40 m/s; yaw error rms 0.19 > 0.15 rad/s; joint-stop margin -0.033 rad (RR_calf_joint, PAST the stop) |
| CMB-STOP-FRONTLOAD-PUSH | pass |  | 0.18 / 0.04 / 0.12 | 3.2 / 8.4 | 2.60 | 0.22 | joint-stop margin -0.050 rad (RL_calf_joint, PAST the stop) |
| CMB-STEER6-DAMP | pass |  | 1.97 / 0.36 / 0.19 | 6.1 / 5.0 | - | - | vx error rms 1.97 > 0.60 m/s; yaw error rms 0.19 > 0.15 rad/s; joint-stop margin -0.120 rad (RR_calf_joint, PAST the stop) |
| CMB-HALFBLOCK-D10 | pass |  | 0.12 / 0.04 / 0.15 | 3.6 / 5.0 | - | - | joint-stop margin -0.019 rad (RR_calf_joint, PAST the stop); body height varies 0.130 m in steady motion |
| CMB-SLOPE15-REARLOAD | pass |  | 0.81 / 0.02 / 0.06 | 1.7 / 17.0 | - | - | vx error rms 0.81 > 0.25 m/s; joint-stop margin -0.024 rad (RL_calf_joint, PAST the stop) |
| CMB-STEER6-DAMP-PUSH | pass |  | 1.97 / 0.33 / 0.20 | 6.1 / 5.0 | - | - | vx error rms 1.97 > 0.60 m/s; yaw error rms 0.20 > 0.15 rad/s; push at 6.5 s (right): not recovered within 2.0 s ... |
| CMB-STAND-MAST-PUSH-DOU | pass |  | 0.01 / 0.05 / 0.06 | 0.6 / 3.8 | - | 0.44 |  |

## 4. Sim-to-hardware isolations (same command, terrain and seed as the nominal pair)

| case | outcome | finish s (delta) | vx err rms (delta) | tilt peak deg (delta) | evidence |
|---|---|---|---|---|---|
| S2H-A-NOISE | pass | 18.92 | 1.41 | 4.5 | obs error rms: base_ang_vel 0.114, projected_gravity 0.029, joint_pos_rel 0.006, joint_vel_rel 0.288 |
| S2H-A-ENC | pass | 19.17 | 1.51 | 4.8 | obs error rms: joint_pos_rel 0.007 |
| S2H-A-IMU | pass | 19.02 | 1.44 | 5.3 | obs error rms: base_ang_vel 0.022, projected_gravity 0.011 |
| S2H-A-D10 | pass | 19.06 | 1.44 | 4.0 | effective delay 10.0-10.0 ms (mean 10.0) |
| S2H-A-D20 | pass | 19.87 | 1.66 | 6.2 | effective delay 20.0-20.0 ms (mean 20.0) |
| S2H-A-DOU | pass | 19.24 | 1.50 | 5.0 | effective delay 0.0-20.0 ms (mean 10.1) |
| S2H-A-MFGI5 | pass | 19.27 | 1.54 | 4.7 | mass x0.961..1.050, inertia x0.934..1.062, kp x1.000..1.000 |
| S2H-A-MFGA5 | pass | 18.97 | 1.43 | 5.4 | mass x1.000..1.000, inertia x1.000..1.000, kp x0.961..1.047 |
| S2H-A-MFGA2 | pass | 19.04 | 1.45 | 4.1 | mass x1.000..1.000, inertia x1.000..1.000, kp x0.985..1.019 |
| S2H-B-NOISE | pass | - | 0.40 (-0.01) | 4.0 (-0.3) | obs error rms: base_ang_vel 0.116, projected_gravity 0.029, joint_pos_rel 0.006, joint_vel_rel 0.289 |
| S2H-B-ENC | pass | - | 0.40 (-0.02) | 3.8 (-0.5) | obs error rms: joint_pos_rel 0.009 |
| S2H-B-IMU | pass | - | 0.42 (+0.00) | 3.6 (-0.7) | obs error rms: base_ang_vel 0.018, projected_gravity 0.012 |
| S2H-B-D10 | pass | - | 0.37 (-0.05) | 4.0 (-0.3) | effective delay 10.0-10.0 ms (mean 10.0) |
| S2H-B-D20 | pass | - | 0.28 (-0.14) | 4.1 (-0.2) | effective delay 20.0-20.0 ms (mean 20.0) |
| S2H-B-DOU | pass | - | 0.37 (-0.04) | 4.3 (-0.1) | effective delay 0.0-20.0 ms (mean 9.9) |
| S2H-B-MFGI5 | pass | - | 0.42 (+0.01) | 4.4 (+0.1) | mass x0.950..1.043, inertia x0.943..1.073, kp x1.000..1.000 |
| S2H-B-MFGA5 | pass | - | 0.41 (-0.00) | 3.7 (-0.6) | mass x1.000..1.000, inertia x1.000..1.000, kp x0.952..1.048 |
| S2H-B-MFGI2 | pass | - | 0.41 (-0.00) | 4.3 (-0.1) | mass x0.980..1.017, inertia x0.977..1.029, kp x1.000..1.000 |

## 5. Combined cases (2-3 named factors) and their controls

- **CMB-MIXLOW-MU-COM** [command+friction+payload] -> pass; parent CMD-MIX-A: pass; controls CMD-MIX-A: pass
- **CMB-MIXMOD-MU-COM** [command+friction+payload] -> pass; parent CMD-MIX-B: pass; controls CMD-MIX-B: pass
- **CMB-MIXMOD-MU-COM-M** [command+friction+payload] -> pass; parent CMD-MIX-B: pass; controls CMB-MIXMOD-MU-COM: pass
- **CMB-FRLOAD-RTURN-PUSH** [command+payload+push] -> pass; parent CMD-TURN4-R: pass; controls CMD-TURN4-R: pass, PAY-FR-V4: pass
- **CMB-FLLOAD-LTURN-PUSH** [command+payload+push] -> pass; parent CMD-TURN4-L: pass; controls CMD-TURN4-L: pass, PAY-FL-V4: pass, CMB-FRLOAD-RTURN-PUSH: pass
- **CMB-DASH-UNEVEN-DOU** [terrain+delay] -> pass; parent S2H-A-NOM: -; controls S2H-A-DOU: pass
- **CMB-DASH-WET-PAY** [friction+payload] -> pass; parent FB-NOM-s01: pass; controls FB-MU020-s01: pass
- **CMB-DASH-D20-NOISE** [sensor+delay] -> pass; parent S2H-A-NOM: -; controls S2H-A-D20: pass, S2H-A-NOISE: pass
- **CMB-STOP-FRONTLOAD-PUSH** [command+payload+push] -> pass; parent CMD-STOP-4: pass; controls PAY-FRONT-STOP4: pass, PSH-STOP-L: pass
- **CMB-STEER6-DAMP** [command+friction] -> pass; parent CMD-HS-STEER-6: pass; controls CMD-HS-STEER-6: pass
- **CMB-HALFBLOCK-D10** [terrain+delay] -> pass; parent TER-HALFBLOCK8-R-V2: -; controls -
- **CMB-SLOPE15-REARLOAD** [terrain+payload] -> pass; parent SLP-UP15-V2: pass; controls SLP-UP15-V2: pass
- **CMB-DASH-MFGA5-ENC** [sensor+mfg] -> pass; parent S2H-A-NOM: -; controls S2H-A-MFGA5: pass, S2H-A-ENC: pass
- **CMB-STEER6-DAMP-PUSH** [command+friction+push] -> pass; parent CMD-HS-STEER-6: pass; controls CMB-STEER6-DAMP: pass, CMD-HS-STEER-6: pass
- **CMB-STAND-MAST-PUSH-DOU** [payload+push+delay] -> pass; parent CMD-STAND: pass; controls PSH-STAND-R: pass

## 6. Tracking concerns (team diagnostic thresholds)

- FB-NOM-s01: vx error rms 1.61 > 0.70 m/s
- FB-MU020-s01: vx error rms 2.09 > 0.70 m/s
- FB-MU035-s01: vx error rms 1.67 > 0.70 m/s
- FB-MU080-s01: vx error rms 1.54 > 0.70 m/s
- FB-RR006-s01: vx error rms 1.24 > 0.70 m/s
- FB-RR015-s01: vx error rms 1.98 > 0.70 m/s
- FB-EVEN10-s01: vx error rms 1.53 > 0.70 m/s
- FB-EVEN35-s01: vx error rms 1.80 > 0.70 m/s
- FB-UNEVEN-s01: vx error rms 1.72 > 0.70 m/s
- FB-MUSTRIP-s01: vx error rms 1.66 > 0.70 m/s
- FB-SPLIT-L-s01: vx error rms 1.53 > 0.70 m/s
- FB-MURAND-s01: vx error rms 1.65 > 0.70 m/s
- FB-LAUNCHRAMP-s01: vx error rms 1.31 > 0.70 m/s
- FB-BRAKE-s01: vx error rms 1.43 > 0.70 m/s
- FB-YAW-L-s01: vx error rms 1.81 > 0.70 m/s; yaw error rms 0.22 > 0.15 rad/s
- FB-YAW-R-s01: vx error rms 1.80 > 0.70 m/s; yaw error rms 0.21 > 0.15 rad/s
- CMD-V6: vx error rms 0.77 > 0.60 m/s
- CMD-YAW-L-HIMU: yaw error rms 0.15 > 0.15 rad/s
- CMD-YAW-R-HIMU: yaw error rms 0.15 > 0.15 rad/s
- CMD-MIX-B: vy error rms 0.23 > 0.15 m/s
- CMD-TURN4-R: vx error rms 0.79 > 0.40 m/s
- CMD-TURN4-L: vx error rms 0.79 > 0.40 m/s
- CMD-HS-STEER-6: vx error rms 1.85 > 0.60 m/s; yaw error rms 0.18 > 0.15 rad/s
- CMD-HS-STEER-6-MAX: vx error rms 2.11 > 0.60 m/s; yaw error rms 0.22 > 0.15 rad/s
- CMD-HS-LAT-5: vx error rms 0.63 > 0.50 m/s; vy error rms 0.21 > 0.15 m/s
- TER-UNEVEN6-V2-s01: vx error rms 0.30 > 0.25 m/s
- TER-UNEVEN10-V2-s01: vx error rms 0.31 > 0.25 m/s
- TER-UNEVEN6-V4-s01: vx error rms 0.79 > 0.40 m/s
- TER-BAR10-V2: vx error rms 0.55 > 0.25 m/s
- SLP-UP10-V4: vx error rms 0.80 > 0.40 m/s
- SLP-UP15-V2: vx error rms 0.65 > 0.25 m/s
- SLP-UP25-V2: vx error rms 1.85 > 0.25 m/s
- SLP-STOP15: vx error rms 0.33 > 0.25 m/s
- PSH-CRUISE-L-V6: vx error rms 0.96 > 0.60 m/s; push at 8.0 s (left): not recovered within 2.0 s
- PSH-TURN-R4-OUT: vx error rms 0.81 > 0.40 m/s; yaw error rms 0.15 > 0.15 rad/s
- S2H-A-NOISE: vx error rms 1.41 > 0.70 m/s
- S2H-A-ENC: vx error rms 1.51 > 0.70 m/s
- S2H-A-IMU: vx error rms 1.44 > 0.70 m/s
- S2H-A-D10: vx error rms 1.44 > 0.70 m/s
- S2H-A-D20: vx error rms 1.66 > 0.70 m/s
- S2H-A-DOU: vx error rms 1.50 > 0.70 m/s
- S2H-A-MFGI5: vx error rms 1.54 > 0.70 m/s
- S2H-A-MFGA5: vx error rms 1.43 > 0.70 m/s
- S2H-A-MFGA2: vx error rms 1.45 > 0.70 m/s
- S2H-B-NOM: vx error rms 0.42 > 0.40 m/s
- S2H-B-NOISE: vx error rms 0.40 > 0.40 m/s; yaw error rms 0.15 > 0.15 rad/s
- S2H-B-ENC: yaw error rms 0.15 > 0.15 rad/s
- S2H-B-IMU: vx error rms 0.42 > 0.40 m/s
- S2H-B-D10: yaw error rms 0.15 > 0.15 rad/s
- S2H-B-D20: yaw error rms 0.16 > 0.15 rad/s
- S2H-B-DOU: yaw error rms 0.15 > 0.15 rad/s
- S2H-B-MFGI5: vx error rms 0.42 > 0.40 m/s
- S2H-B-MFGA5: vx error rms 0.41 > 0.40 m/s; yaw error rms 0.16 > 0.15 rad/s
- S2H-B-MFGI2: vx error rms 0.41 > 0.40 m/s
- CMB-MIXMOD-MU-COM: vx error rms 0.52 > 0.40 m/s; vy error rms 0.34 > 0.15 m/s
- CMB-MIXMOD-MU-COM-M: vx error rms 0.52 > 0.40 m/s; vy error rms 0.34 > 0.15 m/s
- CMB-FRLOAD-RTURN-PUSH: vx error rms 0.54 > 0.40 m/s; yaw error rms 0.19 > 0.15 rad/s
- CMB-FLLOAD-LTURN-PUSH: vx error rms 0.54 > 0.40 m/s; yaw error rms 0.19 > 0.15 rad/s
- CMB-DASH-UNEVEN-DOU: vx error rms 1.65 > 0.70 m/s
- CMB-DASH-WET-PAY: vx error rms 2.78 > 0.70 m/s
- CMB-DASH-D20-NOISE: vx error rms 1.64 > 0.70 m/s
- CMB-STEER6-DAMP: vx error rms 1.97 > 0.60 m/s; yaw error rms 0.19 > 0.15 rad/s
- CMB-SLOPE15-REARLOAD: vx error rms 0.81 > 0.25 m/s
- CMB-DASH-MFGA5-ENC: vx error rms 1.43 > 0.70 m/s
- CMB-STEER6-DAMP-PUSH: vx error rms 1.97 > 0.60 m/s; yaw error rms 0.20 > 0.15 rad/s; push at 6.5 s (right): not recovered within 2.0 s


## 7. Posture and actuation concerns (team diagnostic thresholds)

- FB-NOM-s01: joint-stop margin -0.161 rad (RR_calf_joint, PAST the stop); a leg joint spends 14% of the run above its no-load speed (zero torque)
- FB-MU020-s01: joint-stop margin -0.182 rad (RR_calf_joint, PAST the stop); a leg joint spends 15% of the run above its no-load speed (zero torque)
- FB-MU035-s01: joint-stop margin -0.163 rad (RL_calf_joint, PAST the stop); a leg joint spends 14% of the run above its no-load speed (zero torque)
- FB-MU080-s01: joint-stop margin -0.149 rad (RL_calf_joint, PAST the stop); body height varies 0.081 m in steady motion; a leg joint spends 14% of the run above its no-load speed (zero torque)
- FB-RR006-s01: joint-stop margin -0.159 rad (RL_calf_joint, PAST the stop); body height varies 0.090 m in steady motion; a leg joint spends 13% of the run above its no-load speed (zero torque)
- FB-RR015-s01: joint-stop margin -0.134 rad (RL_calf_joint, PAST the stop); a leg joint spends 15% of the run above its no-load speed (zero torque)
- FB-EVEN10-s01: joint-stop margin -0.175 rad (RL_calf_joint, PAST the stop); a leg joint spends 14% of the run above its no-load speed (zero torque)
- FB-EVEN35-s01: joint-stop margin -0.163 rad (RR_calf_joint, PAST the stop); body height varies 0.107 m in steady motion; a leg joint spends 13% of the run above its no-load speed (zero torque)
- FB-UNEVEN-s01: joint-stop margin -0.153 rad (RL_calf_joint, PAST the stop); a leg joint spends 14% of the run above its no-load speed (zero torque)
- FB-MUSTRIP-s01: joint-stop margin -0.180 rad (RR_calf_joint, PAST the stop); body height varies 0.088 m in steady motion; a leg joint spends 14% of the run above its no-load speed (zero torque)
- FB-SPLIT-L-s01: joint-stop margin -0.174 rad (RL_calf_joint, PAST the stop); a leg joint spends 15% of the run above its no-load speed (zero torque)
- FB-MURAND-s01: joint-stop margin -0.167 rad (RL_calf_joint, PAST the stop); a leg joint spends 14% of the run above its no-load speed (zero torque)
- FB-LAUNCHRAMP-s01: joint-stop margin -0.165 rad (RR_calf_joint, PAST the stop); a leg joint spends 14% of the run above its no-load speed (zero torque)
- FB-BRAKE-s01: joint-stop margin -0.146 rad (RL_calf_joint, PAST the stop); a leg joint spends 9% of the run above its no-load speed (zero torque)
- FB-YAW-L-s01: joint-stop margin -0.169 rad (RR_calf_joint, PAST the stop); a leg joint spends 12% of the run above its no-load speed (zero torque)
- FB-YAW-R-s01: joint-stop margin -0.154 rad (RL_calf_joint, PAST the stop); a leg joint spends 13% of the run above its no-load speed (zero torque)
- CMD-V4: joint-stop margin +0.005 rad (RR_calf_joint)
- CMD-V6: joint-stop margin -0.125 rad (RL_calf_joint, PAST the stop); a leg joint spends 14% of the run above its no-load speed (zero torque)
- CMD-STOP-4: joint-stop margin +0.005 rad (RR_calf_joint)
- CMD-FWD-REV: joint-stop margin -0.034 rad (RL_calf_joint, PAST the stop)
- CMD-MIX-B: joint-stop margin +0.023 rad (RR_calf_joint)
- CMD-TURN4-R: joint-stop margin +0.026 rad (RL_calf_joint)
- CMD-TURN4-L: joint-stop margin +0.019 rad (RR_calf_joint)
- CMD-HS-STEER-6: joint-stop margin -0.111 rad (RR_calf_joint, PAST the stop)
- CMD-HS-STEER-6-MAX: joint-stop margin -0.114 rad (RR_calf_joint, PAST the stop)
- CMD-HS-LAT-5: joint-stop margin -0.044 rad (RL_calf_joint, PAST the stop)
- CMD-STOPGO: joint-stop margin +0.005 rad (RR_calf_joint)
- TER-UNEVEN6-V2-s01: joint-stop margin -0.055 rad (RL_calf_joint, PAST the stop)
- TER-UNEVEN10-V2-s01: joint-stop margin -0.022 rad (RR_calf_joint, PAST the stop)
- TER-UNEVEN6-V4-s01: joint-stop margin -0.114 rad (RR_calf_joint, PAST the stop)
- TER-BAR10-V2: pitch peak 23.8 deg (outside push windows); joint-stop margin -0.032 rad (RR_calf_joint, PAST the stop); body height varies 0.313 m in steady motion
- TER-BAR5-V4: joint-stop margin -0.103 rad (RR_calf_joint, PAST the stop)
- TER-HALFBLOCK8-L-V2: joint-stop margin +0.005 rad (RL_calf_joint); body height varies 0.119 m in steady motion
- SLP-UP10-V4: joint-stop margin +0.003 rad (RR_calf_joint)
- SLP-UP15-V2: joint-stop margin +0.035 rad (RR_calf_joint)
- SLP-UP25-V2: joint-stop margin -0.019 rad (RR_calf_joint, PAST the stop)
- SLP-STOP15: joint-stop margin +0.035 rad (RR_calf_joint)
- PAY-C-V4: joint-stop margin -0.049 rad (RL_calf_joint, PAST the stop)
- PAY-FR-V4: joint-stop margin -0.039 rad (RL_calf_joint, PAST the stop)
- PAY-FL-V4: joint-stop margin -0.033 rad (RR_calf_joint, PAST the stop)
- PAY-HIGH-STOP4: joint-stop margin -0.048 rad (RL_calf_joint, PAST the stop)
- PAY-FRONT-STOP4: joint-stop margin -0.050 rad (RL_calf_joint, PAST the stop)
- PSH-CRUISE-L-V6: joint-stop margin -0.124 rad (RL_calf_joint, PAST the stop); a leg joint spends 10% of the run above its no-load speed (zero torque)
- PSH-TURN-R4-OUT: joint-stop margin +0.026 rad (RL_calf_joint)
- PSH-STOP-L: joint-stop margin +0.005 rad (RR_calf_joint)
- S2H-A-NOISE: joint-stop margin -0.155 rad (RR_calf_joint, PAST the stop); a leg joint spends 15% of the run above its no-load speed (zero torque)
- S2H-A-ENC: joint-stop margin -0.160 rad (RR_calf_joint, PAST the stop); body height varies 0.081 m in steady motion; a leg joint spends 14% of the run above its no-load speed (zero torque)
- S2H-A-IMU: joint-stop margin -0.153 rad (RL_calf_joint, PAST the stop); body height varies 0.082 m in steady motion; a leg joint spends 14% of the run above its no-load speed (zero torque)
- S2H-A-D10: joint-stop margin -0.185 rad (RL_calf_joint, PAST the stop); body height varies 0.089 m in steady motion; a leg joint spends 15% of the run above its no-load speed (zero torque)
- S2H-A-D20: joint-stop margin -0.191 rad (RR_calf_joint, PAST the stop); body height varies 0.089 m in steady motion; a leg joint spends 15% of the run above its no-load speed (zero torque)
- S2H-A-DOU: joint-stop margin -0.194 rad (RR_calf_joint, PAST the stop); body height varies 0.085 m in steady motion; a leg joint spends 15% of the run above its no-load speed (zero torque)
- S2H-A-MFGI5: joint-stop margin -0.161 rad (RR_calf_joint, PAST the stop); a leg joint spends 14% of the run above its no-load speed (zero torque)
- S2H-A-MFGA5: joint-stop margin -0.155 rad (RR_calf_joint, PAST the stop); a leg joint spends 14% of the run above its no-load speed (zero torque)
- S2H-A-MFGA2: joint-stop margin -0.153 rad (RR_calf_joint, PAST the stop); body height varies 0.084 m in steady motion; a leg joint spends 14% of the run above its no-load speed (zero torque)
- S2H-B-NOM: joint-stop margin +0.002 rad (RR_calf_joint)
- S2H-B-NOISE: joint-stop margin +0.021 rad (RL_calf_joint)
- S2H-B-ENC: joint-stop margin +0.039 rad (RR_calf_joint)
- S2H-B-D10: joint-stop margin -0.008 rad (RR_calf_joint, PAST the stop)
- S2H-B-D20: joint-stop margin -0.023 rad (RL_calf_joint, PAST the stop)
- S2H-B-DOU: joint-stop margin -0.018 rad (RR_calf_joint, PAST the stop)
- S2H-B-MFGI5: joint-stop margin -0.002 rad (RR_calf_joint, PAST the stop)
- S2H-B-MFGA5: joint-stop margin +0.019 rad (RL_calf_joint)
- S2H-B-MFGI2: joint-stop margin +0.006 rad (RL_calf_joint)
- CMB-MIXLOW-MU-COM: joint-stop margin -0.042 rad (RR_calf_joint, PAST the stop)
- CMB-MIXMOD-MU-COM: joint-stop margin -0.049 rad (RR_calf_joint, PAST the stop)
- CMB-MIXMOD-MU-COM-M: joint-stop margin -0.047 rad (RL_calf_joint, PAST the stop)
- CMB-FRLOAD-RTURN-PUSH: joint-stop margin -0.029 rad (RL_calf_joint, PAST the stop)
- CMB-FLLOAD-LTURN-PUSH: joint-stop margin -0.033 rad (RR_calf_joint, PAST the stop)
- CMB-DASH-UNEVEN-DOU: joint-stop margin -0.194 rad (RR_calf_joint, PAST the stop); body height varies 0.090 m in steady motion; a leg joint spends 14% of the run above its no-load speed (zero torque)
- CMB-DASH-WET-PAY: joint-stop margin -0.160 rad (RL_calf_joint, PAST the stop); a leg joint spends 12% of the run above its no-load speed (zero torque)
- CMB-DASH-D20-NOISE: joint-stop margin -0.186 rad (RR_calf_joint, PAST the stop); a leg joint spends 15% of the run above its no-load speed (zero torque)
- CMB-STOP-FRONTLOAD-PUSH: joint-stop margin -0.050 rad (RL_calf_joint, PAST the stop)
- CMB-STEER6-DAMP: joint-stop margin -0.120 rad (RR_calf_joint, PAST the stop)
- CMB-HALFBLOCK-D10: joint-stop margin -0.019 rad (RR_calf_joint, PAST the stop); body height varies 0.130 m in steady motion
- CMB-SLOPE15-REARLOAD: joint-stop margin -0.024 rad (RL_calf_joint, PAST the stop)
- CMB-DASH-MFGA5-ENC: joint-stop margin -0.162 rad (RR_calf_joint, PAST the stop); body height varies 0.082 m in steady motion; a leg joint spends 14% of the run above its no-load speed (zero torque)
- CMB-STEER6-DAMP-PUSH: joint-stop margin -0.120 rad (RR_calf_joint, PAST the stop)


Thresholds (team diagnostics, not organiser rules): vx_err_abs 0.25, vx_err_rel 0.1, vy_err 0.15, wz_err 0.15, straight_wz_mean 0.05, heading_drift_deg 10.0, stand_creep_m 0.1, stand_yaw_deg 5.0, tilt_deg 15.0, nosedive_deg 8.0, clear_trunk_m 0.15, clear_knee_m 0.06, joint_margin_rad 0.05, self_clearance_m 0.02, height_range_m 0.08, push_recover_s 2.0, leg_overspeed_frac 0.05, wheel_clip_frac 0.5, slip_back_m 0.3, stall_s 3.0, stall_frac 0.2

## 8. Did the configured disturbances take effect?

959 / 959 checks passed over 123 cases that ran.

## 9. Coverage gaps (requested command outside this checkpoint's deploy range)

- CMD-LAT-L-MAX [pass]: vy +1 -> +0.5 (range -0.5..+0.5)
- CMD-LAT-R-MAX [pass]: vy -1 -> -0.5 (range -0.5..+0.5)

## 10. Not run in this session

None.
