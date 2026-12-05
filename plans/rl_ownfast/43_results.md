# 43: results, next stage on d1b @199 (5 Dec 2026, overnight run)

Plan: `43_agreed.md` (Claude + Codex). Code: task Phase4-R43, `rl/r43_bc.py`, launcher `scripts/rl_ownfast/r43_train.sh`,
screens `scripts/rl_ownfast/r43_screen.sh`.

## Verdict

**No arm beats d1b @199 overall. Keep d1b @199 as the candidate.**

- **C @199** (leg motor randomisation plus payload-sprint copy release) is the most robust variant: random-robot loaded
  falls 12 → 6, grass contacts 17 → 11, 10 cm step falls 2 → 0. It costs tracking (mid rms 0.14 → 0.19), so it is a
  payload / robustness alternative, not a replacement.
- **The launch nose-down dip was not fixed.** Three rounds (copy kept; copy ×0.1 on launch rows; copy ×0 on launch
  thigh / calf outputs with hinge weight up to 4) moved it by at most 0.3°.
- **Every continuation, the control included, lost some tracking** (mid rms 0.135 → 0.17-0.19). Continuing d1b in its
  own task drifts the mid band, where no copy holds it.

## Runs

All arms: warm start from d1b @199, anchor d1b @199 (λ 100), LR 1e-5, 200 updates, 4096 × 48. All trained with exit 0.

| Arm | What it adds | Round |
|---|---|---|
| A | control | 1 |
| B | launch hinge (weight 1, standing pitch + 0.75°) | 1 |
| C | B + leg_motor_dr (kp, kd, sag incl. deep, leg torque) + copy ×0.1 on randomised and loaded sprint rows + delay 0-25 ms | 1 |
| D | C + rolling resistance 0.012-0.020 on 20 % | 1 |
| B2, B2-w2, C2, D2 | launch-row copy ×0.1 on all outputs | 2 (stopped at update 100: no launch change) |
| B-r3w2, **B-r3w4**, C-r3w2, **D-r3w2** | launch-row copy ×0 on thigh / calf only (Codex), hinge 2 or 4, cap 2°, release ramp 20, mask +0.2 s | 3 |

Round 2 and the other round 3 arms were screened at update 100 only; their final batteries were stopped to free the
CPUs.

## Base checkpoint selection

d1b @40-199 are within noise of each other. @199 was chosen; see `43_agreed.md`.

## Launch (from the 0 / 20 ms delay-sweep traces; D33 + N35, 2 seeds)

All values in degrees nose-down (above the standing pitch) and centimetres.

```
label                  lat | stand pitch | pre-onset | peak nose-down above stand | early(0-0.7s) peak | crouch cm | t->2.4 | t->4.0 m/s | n
d1b_199                  0 |  0.06 |  0.13 |  3.16 |  2.63 |  3.8 | 0.71 | 1.71 | 8
d1b_199                 20 |  0.16 |  0.16 |  2.87 |  2.42 |  3.9 | 0.78 | 1.48 | 8
r43a_d1b199_199          0 | -0.02 |  0.01 |  3.28 |  2.75 |  3.9 | 0.71 | 1.71 | 4
r43a_d1b199_199         20 |  0.06 |  0.04 |  2.75 |  2.27 |  3.9 | 0.79 | 1.46 | 4
r43b_d1b199_199          0 | -0.02 |  0.01 |  3.20 |  2.68 |  3.8 | 0.72 | 1.71 | 4
r43b_d1b199_199         20 |  0.06 |  0.05 |  2.66 |  2.18 |  3.9 | 0.78 | 1.46 | 4
r43c_d1b199_199          0 | -0.03 |  0.00 |  3.22 |  2.70 |  3.8 | 0.72 | 1.71 | 4
r43c_d1b199_199         20 |  0.05 |  0.04 |  2.68 |  2.22 |  3.8 | 0.78 | 1.46 | 4
r43d_d1b199_199          0 | -0.03 |  0.00 |  3.26 |  2.73 |  3.8 | 0.72 | 1.72 | 4
r43d_d1b199_199         20 |  0.05 |  0.04 |  2.74 |  2.26 |  3.9 | 0.79 | 1.46 | 4
r43b_d1b199_r3w4_199     0 | -0.02 |  0.01 |  3.16 |  2.66 |  3.9 | 0.72 | 1.71 | 4
r43b_d1b199_r3w4_199    20 |  0.06 |  0.05 |  2.58 |  2.18 |  3.9 | 0.78 | 1.46 | 4
r43d_d1b199_r3w2_199     0 | -0.03 | -0.00 |  3.28 |  2.73 |  3.8 | 0.72 | 1.72 | 4
r43d_d1b199_r3w2_199    20 |  0.05 |  0.05 |  2.70 |  2.23 |  3.9 | 0.78 | 1.46 | 4
```

- Every arm is within 0.3° of d1b. B-r3w4 is best: 3.16 / 2.58° at 0 / 20 ms, against 3.16 / 2.87° for d1b.
- Standing pitch, pre-onset pitch, crouch (3.8-3.9 cm) and the times to 2.4 and 4 m/s are unchanged. Nothing got worse,
  but nothing got fixed.

**Why the dip resists:**
1. The launch rows are r14 "top" rows (copy weight 3), so the copy pull dominates. Even at copy ×0 on thigh / calf the
   change is small.
2. The action std is frozen at d1b's (`XT_STD_KEEP`) and the LR is 1e-5. Exploration is too small to find a new launch
   in 200 updates.
3. In training the launch window is mostly mid-speed accelerations: mean launch pitch about 0.5°, with about 37 % of
   window steps over threshold. The full stand-to-7 step that produces the 3° dip in the evaluation seems rare in the
   training command mix.

## Robustness and speed (run_limits, 2 seeds × D33 / N35; random robots = the 120 fixed draws)

```
ckpt      | t100 0/10/15/20ms   cont0-20 | 25/30ms cont | pl@0 2.5-12.5 mean  pl@20 mean  plFall | stops fall | MC unl held/mean100/fall/cont | MC ld fall/cont/held | launch nose-down max / h-drop
d1b_199   | 17.67 / 17.28 / 17.28 / 17.44   0 |  6 | 19.69  19.22  0 | 0 | 5.33/4.95/1/15 | 12/23/5.18 | -
r43a_d1b199_199 | 17.69 / 17.26 / 17.28 / 17.45   0 |  5 | 19.68  19.22  0 | 0 | 5.33/4.95/2/20 | 10/26/5.15 | 3.3 / 3.9cm
r43b_d1b199_199 | 17.67 / 17.27 / 17.29 / 17.46   0 |  3 | 19.68  19.22  0 | 0 | 5.32/4.95/1/13 | 11/21/5.16 | 3.2 / 3.8cm
r43c_d1b199_199 | 17.68 / 17.26 / 17.28 / 17.42   0 |  6 | 19.67  19.22  0 | 0 | 5.33/4.95/0/19 | 6/20/5.16 | 3.2 / 3.8cm
r43d_d1b199_199 | 17.69 / 17.26 / 17.29 / 17.45   0 |  5 | 19.68  19.22  0 | 0 | 5.32/4.94/2/22 | 8/22/5.15 | 3.3 / 3.8cm
r43b_d1b199_r3w4_199 | 17.68 / 17.27 / 17.30 / 17.44   0 |  4 | 19.67  19.23  0 | 0 | 5.32/4.94/2/19 | 11/25/5.17 | 3.2 / 3.9cm
r43d_d1b199_r3w2_199 | 17.72 / 17.29 / 17.31 / 17.44   0 |  4 | 19.70  19.22  0 | 0 | 5.34/4.96/4/21 | 7/22/5.15 | 3.3 / 3.8cm
```

### 100 m on the 33-35 wheel (2 seeds): t100 s, F fall, S self-contact
| policy | D33 0ms | D33 15ms | D33 20ms | D35 0ms | D35 15ms | D35 20ms | N33 0ms | N33 15ms | N33 20ms | N35 0ms | N35 15ms | N35 20ms | 30 ms (D33/N35) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d1b @199 | 18.1 | 17.7 | 17.9 | 17.5 | 17.1 | 17.3 | 17.7 | 17.3 | 17.4 | 17.2 | 16.9 | 17.0 | 18.4S / 17.2S |
| A control | 18.2 | 17.7 | 17.9 | 17.6 | 17.1 | 17.2 | 17.8 | 17.3 | 17.5 | 17.2 | 16.9 | 17.0 | 18.4S / 17.2S |
| B launch | 18.1 | 17.7 | 17.9 | 17.5 | 17.1 | 17.2 | 17.7 | 17.3 | 17.5 | 17.2 | 16.9 | 17.0 | 18.4S / 17.2 |
| C +DR/payload | 18.1 | 17.6 | 17.8 | 17.5 | 17.1 | 17.2 | 17.7 | 17.3 | 17.5S | 17.2 | 16.9 | 17.0 | 18.4S / 17.3S |
| D +turf | 18.2 | 17.7 | 17.9 | 17.5 | 17.1 | 17.2 | 17.7 | 17.3 | 17.4 | 17.2 | 16.9 | 17.1 | 18.4S / 17.3S |
| B-r3w4 | 18.1 | 17.7 | 17.8 | 17.5 | 17.2 | 17.2 | 17.7 | 17.3 | 17.5 | 17.2 | 16.9 | 17.0 | 18.4S / 17.2 |
| D-r3w2 | 18.2 | 17.7 | 17.8 | 17.5 | 17.2 | 17.2 | 17.7 | 17.3 | 17.4S | 17.3 | 16.9 | 17.0 | 18.3S / 17.2 |

### Gate (flip law, nominal wheel)
| policy | dash | gain | mid | launch | slope | lat | obst | push | payload | stand | mid_rms_0 | mid_rms_20 | stand_leg_rms | stand_creep_m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d1b @199 | 24/24 | 3/5 (fell 0, self 2) | 28/28 | 16/16 | 19/21 (fell 0, self 1) | 8/8 | 11/18 (fell 2, self 5) | 17/17 | 13/17 (fell 4, self 0) | 2/2 |  |  |  | 0.482 |
| A control | 24/24 | 3/5 (fell 0, self 2) | 28/28 | 16/16 | 20/21 (fell 0, self 0) | 8/8 | 12/18 (fell 2, self 5) | 17/17 | 14/17 (fell 3, self 0) | 2/2 | 0.170 | 0.145 | 0.014 | 0.487 |
| B launch | 24/24 | 3/5 (fell 1, self 2) | 28/28 | 16/16 | 19/21 (fell 0, self 1) | 8/8 | 12/18 (fell 1, self 5) | 17/17 | 12/17 (fell 5, self 1) | 2/2 | 0.180 | 0.155 | 0.014 | 0.489 |
| C +DR/payload | 24/24 | 4/5 (fell 0, self 1) | 28/28 | 16/16 | 19/21 (fell 0, self 1) | 8/8 | 12/18 (fell 0, self 6) | 17/17 | 12/17 (fell 5, self 0) | 2/2 | 0.185 | 0.152 | 0.014 | 0.490 |
| D +turf | 24/24 | 4/5 (fell 0, self 1) | 28/28 | 16/16 | 19/21 (fell 0, self 1) | 8/8 | 13/18 (fell 0, self 5) | 17/17 | 12/17 (fell 5, self 2) | 2/2 | 0.177 | 0.147 | 0.015 | 0.491 |
| B-r3w4 | 24/24 | 3/5 (fell 1, self 1) | 28/28 | 16/16 | 19/21 (fell 0, self 1) | 8/8 | 11/18 (fell 2, self 6) | 17/17 | 13/17 (fell 4, self 0) | 2/2 | 0.170 | 0.146 | 0.014 | 0.489 |
| D-r3w2 | 24/24 | 4/5 (fell 0, self 1) | 28/28 | 16/16 | 19/21 (fell 0, self 1) | 8/8 | 11/18 (fell 0, self 7) | 17/17 | 12/17 (fell 5, self 0) | 2/2 | 0.179 | 0.151 | 0.014 | 0.490 |

### Grass (96 runs at 15/20 ms) and multi-seed
- **d1b @199**: grass TOTAL clean-done 96/96, falls 0, self-contact runs 17, body-contact runs 0
  - kp1.2_lat30: 0/5 (fell 2, contact 5)  lat40: 2/5 (fell 0, contact 3)  obst: 15/36 (fell 1, contact 21)  payload: 63/85 (fell 22, contact 16)  slope25_10kg: 5/5 (fell 0, contact 0)  slope30_10kg: 0/5 (fell 0, contact 0)
- **A control**: grass TOTAL clean-done 96/96, falls 0, self-contact runs 19, body-contact runs 0
  - mid rms over seeds: 0 ms 0.180 (n 21)  15 ms 0.166 (n 21)  20 ms 0.155 (n 21)  30 ms 0.132 (n 21)
  - kp1.2_lat30: 2/5 (fell 0, contact 3)  lat40: 1/5 (fell 1, contact 4)  obst: 17/36 (fell 1, contact 19)  payload: 62/85 (fell 23, contact 15)  slope25_10kg: 5/5 (fell 0, contact 0)  slope30_10kg: 0/5 (fell 0, contact 0)
- **B launch**: grass TOTAL clean-done 96/96, falls 0, self-contact runs 10, body-contact runs 0
  - mid rms over seeds: 0 ms 0.189 (n 21)  15 ms 0.178 (n 21)  20 ms 0.165 (n 21)  30 ms 0.143 (n 21)
  - kp1.2_lat30: 1/5 (fell 1, contact 4)  lat40: 2/5 (fell 1, contact 3)  obst: 14/36 (fell 4, contact 21)  payload: 64/85 (fell 21, contact 16)  slope25_10kg: 5/5 (fell 0, contact 0)  slope30_10kg: 0/5 (fell 0, contact 0)
- **C +DR/payload**: grass TOTAL clean-done 96/96, falls 0, self-contact runs 11, body-contact runs 0
  - mid rms over seeds: 0 ms 0.193 (n 21)  15 ms 0.178 (n 21)  20 ms 0.163 (n 21)  30 ms 0.137 (n 21)
  - kp1.2_lat30: 0/5 (fell 0, contact 5)  lat40: 4/5 (fell 0, contact 1)  obst: 17/36 (fell 2, contact 19)  payload: 60/85 (fell 25, contact 16)  slope25_10kg: 5/5 (fell 0, contact 0)  slope30_10kg: 0/5 (fell 0, contact 0)
- **D +turf**: grass TOTAL clean-done 96/96, falls 0, self-contact runs 14, body-contact runs 0
  - mid rms over seeds: 0 ms 0.184 (n 21)  15 ms 0.170 (n 21)  20 ms 0.154 (n 21)  30 ms 0.128 (n 21)
  - kp1.2_lat30: 1/5 (fell 1, contact 4)  lat40: 2/5 (fell 1, contact 3)  obst: 19/36 (fell 3, contact 17)  payload: 61/85 (fell 24, contact 18)  slope25_10kg: 5/5 (fell 0, contact 0)  slope30_10kg: 0/5 (fell 0, contact 0)
- **B-r3w4**: grass TOTAL clean-done 96/96, falls 0, self-contact runs 14, body-contact runs 0
  - mid rms over seeds: 0 ms 0.178 (n 21)  15 ms 0.167 (n 21)  20 ms 0.155 (n 21)  30 ms 0.131 (n 21)
  - kp1.2_lat30: 0/5 (fell 0, contact 5)  lat40: 2/5 (fell 1, contact 3)  obst: 14/36 (fell 3, contact 22)  payload: 63/85 (fell 22, contact 16)  slope25_10kg: 5/5 (fell 0, contact 0)  slope30_10kg: 0/5 (fell 0, contact 0)
- **D-r3w2**: grass TOTAL clean-done 96/96, falls 0, self-contact runs 20, body-contact runs 0
  - mid rms over seeds: 0 ms 0.189 (n 21)  15 ms 0.174 (n 21)  20 ms 0.162 (n 21)  30 ms 0.136 (n 21)
  - kp1.2_lat30: 0/5 (fell 1, contact 5)  lat40: 2/5 (fell 0, contact 3)  obst: 14/36 (fell 1, contact 22)  payload: 63/85 (fell 22, contact 13)  slope25_10kg: 5/5 (fell 0, contact 0)  slope30_10kg: 0/5 (fell 0, contact 0)

d1b @199's gate tracking (from the 4 Dec run, `analysis/m35_compare/d1_gate.txt`): mid_rms 0 / 20 ms 0.135 / 0.095.
Multi-seed: 0.143 / 0.120 / 0.107.

## Reading

| | Speed 0-20 ms | Random robots: loaded falls / unloaded falls / contacts | Grass contacts | Tracking (multi-seed mid rms, 0 ms) | Obstacles (multi-seed) | Launch dip 0 / 20 ms |
|---|---|---|---|---|---|---|
| d1b @199 | reference | 12 / 1 / 38 | 17 | 0.143 | 15/36 | 3.16 / 2.87 |
| A control | same | 10 / 2 / 46 | 19 | 0.180 | 17/36 | 3.28 / 2.75 |
| B launch | same | 11 / 1 / 34 | 10 | 0.189 | 14/36 | 3.20 / 2.66 |
| **C** | same | **6 / 0 / 39** | 11 | 0.193 | 17/36 | 3.22 / 2.68 |
| D | same | 8 / 2 / 44 | 14 | 0.184 | 19/36 | 3.26 / 2.74 |
| B-r3w4 | same | 11 / 2 / 44 | 14 | 0.178 | 14/36 | 3.16 / 2.58 |
| D-r3w2 | same | 7 / 4 / 43 | 20 | 0.189 | 14/36 | 3.28 / 2.70 |

## Next steps (not launched)

1. **Launch dip**, needs a training-distribution change, not a heavier penalty:
   - add stand-to-sprint step launches (0 → 6-7.2 m/s after a settled stand) as an explicit cohort;
   - release the r14 top-row copy during the first 1.5 s after the step;
   - unfreeze the action std (or raise it slightly) for the thigh / calf outputs;
   - 400+ updates.
2. **Tracking drift:** hold the mid band (2.75-6 m/s) to d1b @199 with a copy (`XT_R5_W` > 0, with d1b as the mid
   teacher) in any continuation of d1b.
3. **Payload robustness:** C's recipe halves loaded falls. Combine it with item 2 so it doesn't cost tracking.
