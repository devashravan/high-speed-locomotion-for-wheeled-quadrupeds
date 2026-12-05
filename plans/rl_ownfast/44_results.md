# 44: results, with plan 43's A and C for attribution (5 Dec 2026)

Plan: `44_plan.md`.
- All four arms trained 400 updates from d1b @199. A server reboot at 15:55 interrupted them; each continued from its
  last checkpoint (`_c` runs). Final checkpoints: E1 / E2 @249, E3 @229, E4 @239 of the continuation.
- Every number below comes from the same batteries as d1b @199: 2,118 runs per policy, measured leg curve, flip law,
  33-35 rad/s wheel where stated.
- Runs per cell: 2 seeds × D33 / N35 unless stated. Random-robot cells are 58 unloaded and 62 loaded robots. With
  these sizes, ±2-3 events is noise.

## Arms

| Label | Base and changes | Updates |
|---|---|---|
| d1b @199 | parent | – |
| 43-A | continuation control (no mid-band copy) | 200, LR 1e-5 |
| 43-C | 43-A + leg-motor randomisation + copy ×0.1 on randomised and loaded sprint rows + launch hinge | 200 |
| **E4** | continuation + **mid-band hold** | 400, LR 2e-5 |
| **E1** | E4 + **launch package** (stand-then-step dashes to 7.2, launch hinge 2, launch copy ×0 on thigh / calf) | 400 |
| **E2** | E1 + **leg-motor randomisation and payload copy release** (43-C's package) | 400 |
| **E3** | E2 + **thigh / calf std ×1.3** | 400 |

## Headline

| | d1b | 43-A | 43-C | E4 | **E1** | E2 | E3 |
|---|---|---|---|---|---|---|---|
| 100 m at 0 / 20 ms (random-robot cells, 4 runs) | 17.67 / 17.44 | 17.69 / 17.45 | 17.68 / 17.42 | 17.68 / 17.39 | 17.68 / 17.43 | 17.70 / 17.40 | 17.68 / 17.41 |
| Random robots, unloaded: held m/s / falls / contacts | 5.33 / 1 / 15 | 5.33 / 2 / 20 | 5.33 / 0 / 19 | 5.35 / 1 / 18 | 5.34 / 1 / 19 | 5.35 / 1 / 16 | 5.34 / 3 / 17 |
| Random robots, **loaded falls** / contacts | 12 / 23 | 10 / 26 | **6** / 20 | 10 / 21 | **7** / 23 | 10 / 23 | **6** / 20 |
| **Grass self-contacts** (96 runs, no falls in any) | 17 | 19 | 11 | 18 | **9** | 19 | 13 |
| **Tracking**, multi-seed mid rms at 0 / 15 / 20 ms | **0.143 / 0.120 / 0.107** | 0.180 / 0.166 / 0.155 | 0.193 / 0.178 / 0.163 | 0.163 / 0.143 / 0.129 | 0.161 / 0.140 / 0.127 | 0.166 / 0.149 / 0.136 | 0.166 / 0.147 / 0.133 |
| Gate mid rms 0 / 20 ms | 0.135 / 0.095 (4 Dec) | 0.170 / 0.145 | 0.185 / 0.152 | 0.153 / 0.120 | 0.152 / 0.117 | 0.155 / 0.125 | 0.159 / 0.121 |
| Launch dip at 0 / 20 ms (° above stand) | 3.16 / 2.87 | 3.28 / 2.75 | 3.22 / 2.68 | 3.28 / 2.75 | 3.19 / 2.64 | 3.18 / 2.61 | 3.21 / 2.58 |
| Crouch, time to 4 m/s | 3.8 cm, 1.71 s | same | same | same | same | same | same |
| Gate obstacles (18) | 11 (2 falls) | 12 (2) | 12 (0) | 11 (1) | 11 (1) | 13 (0) | **15 (0)** |
| Gate gain / slope / payload | 3/5, 19/21, 13/17 | 3/5, 20/21, 14/17 | 4/5, 19/21, 12/17 | 4/5, 19/21, 12/17 | **5/5**, 19/21, 13/17 | **5/5**, **21/21**, 13/17 | 3/5, 19/21, 12/17 |
| Multi-seed obstacles / payload (36 / 85) | 15 / 63 | 17 / 62 | 17 / 60 | 14 / 60 | 16 / **64** | 16 / 62 | 14 / 60 |
| Slope battery 20° / 25° / stress | 88/90, 79/90, 15/36 | – | 88, 80, 17 | 86, 77, 17 | 88, 79, 18 | 88, 80, 18 | 88, 80, 18 |
| Stand: leg rms / creep | – / 0.48 | – / 0.49 | – / 0.49 | 0.014 / 0.49 | 0.014 / 0.49 | 0.014 / 0.49 | 0.015 / 0.49 |

## The four wheel plants (2 seeds)

### 100 m on the 33-35 wheel (2 seeds): t100 s, F fall, S self-contact
| policy | D33 0ms | D33 15ms | D33 20ms | D35 0ms | D35 15ms | D35 20ms | N33 0ms | N33 15ms | N33 20ms | N35 0ms | N35 15ms | N35 20ms | 30 ms (D33/N35) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d1b @199 | 18.1 | 17.7 | 17.9 | 17.5 | 17.1 | 17.3 | 17.7 | 17.3 | 17.4 | 17.2 | 16.9 | 17.0 | 18.4S / 17.2S |
| 43-A control | 18.2 | 17.7 | 17.9 | 17.6 | 17.1 | 17.2 | 17.8 | 17.3 | 17.5 | 17.2 | 16.9 | 17.0 | 18.4S / 17.2S |
| 43-C DR+load | 18.1 | 17.6 | 17.8 | 17.5 | 17.1 | 17.2 | 17.7 | 17.3 | 17.5S | 17.2 | 16.9 | 17.0 | 18.4S / 17.3S |
| E4 mid-hold | 18.2 | 17.7 | 17.8 | 17.5 | 17.1 | 17.2 | 17.7 | 17.3 | 17.4 | 17.2 | 16.9 | 17.0 | 18.3S / 17.2S |
| E1 launch+hold | 18.1 | 17.6 | 17.8 | 17.5 | 17.1 | 17.2 | 17.7 | 17.3 | 17.5 | 17.2 | 16.9 | 17.0 | 18.3S / 17.2 |
| E2 +DR | 18.2 | 17.7 | 17.8 | 17.5 | 17.2 | 17.2 | 17.8 | 17.3 | 17.5 | 17.2 | 16.9 | 17.0 | 18.2S / 17.2 |
| E3 +std | 18.2 | 17.6 | 17.8 | 17.5 | 17.1 | 17.3 | 17.7 | 17.3 | 17.4 | 17.2 | 16.9 | 17.0 | 18.3S / 17.3S |


All within ±0.1 s of d1b at every delay. **No speed gain and no speed loss from any change.**

## One-factor sweeps

Each cell: falls / contacts / mean time or held speed over the axis levels.

```
axis | d1b | 43A | 43C | E4 | E1 | E2 | E3
olat@0 | 0F 4C t17.44 | 0F 2C t17.42 | 0F 3C t17.42 | 0F 3C t17.41 | 0F 3C t17.40 | 0F 3C t17.42 | 0F 2C t17.41
olat@20 | 2F 17C t19.49 | 4F 16C t18.41 | 1F 16C t19.10 | 4F 16C t19.06 | 2F 15C t18.63 | 2F 14C t18.80 | 3F 16C t18.75
kp@0 | 0F 0C t20.54 | 0F 0C t20.52 | 0F 0C t20.53 | 0F 1C t20.54 | 0F 0C t20.56 | 0F 0C t20.55 | 0F 0C t20.56
kp@20 | 0F 4C t20.67 | 0F 4C t20.61 | 0F 3C t20.53 | 0F 4C t20.58 | 0F 4C t20.51 | 0F 4C t20.34 | 1F 3C t20.61
kd@0 | 0F 0C t19.02 | 0F 0C t19.02 | 0F 0C t19.01 | 0F 0C t19.01 | 0F 0C t19.01 | 0F 0C t19.03 | 0F 0C t19.01
kd@20 | 0F 1C t18.61 | 0F 2C t18.61 | 0F 2C t18.62 | 0F 1C t18.58 | 0F 0C t18.57 | 0F 1C t18.59 | 0F 1C t18.56
vnl@0 | 4F 4C t19.31 | 4F 4C t19.29 | 4F 4C t19.20 | 4F 4C t19.27 | 4F 4C t19.26 | 4F 4C t19.21 | 2F 4C t20.10
vnl@20 | 3F 2C t20.16 | 2F 4C t20.51 | 2F 3C t20.34 | 1F 2C t20.66 | 4F 3C t19.71 | 1F 3C t20.52 | 1F 1C t20.53
legtq@0 | 0F 0C t19.38 | 0F 0C t19.38 | 0F 0C t19.39 | 0F 0C t19.39 | 0F 0C t19.42 | 0F 0C t19.43 | 0F 0C t19.39
legtq@20 | 0F 0C t18.98 | 0F 0C t18.96 | 0F 0C t18.94 | 0F 0C t18.97 | 0F 0C t18.99 | 0F 0C t18.99 | 0F 0C t18.97
mu@0 | 0F 0C t18.50 | 0F 0C t18.49 | 0F 0C t18.49 | 0F 0C t18.49 | 0F 0C t18.49 | 0F 0C t18.51 | 0F 0C t18.50
mu@20 | 0F 0C t18.61 | 0F 2C t18.60 | 0F 1C t18.61 | 0F 1C t18.56 | 0F 0C t18.54 | 0F 0C t18.57 | 0F 1C t18.57
noise@20 | 0F 5C t18.14 | - | - | - | - | - | -
soft@0 | 0F 0C t19.22 | 0F 1C t19.21 | 0F 0C t19.20 | 0F 0C t19.19 | 0F 0C t19.22 | 0F 0C t19.27 | 0F 0C t19.27
soft@20 | 0F 12C t19.56 | 0F 10C t19.66 | 1F 11C t19.96 | 1F 9C t19.44 | 0F 12C t20.20 | 0F 11C t19.71 | 0F 12C t19.09
roll@20 | 0F 0C t23.88 | 0F 0C t23.90 | 0F 0C t23.90 | 0F 0C t23.86 | 0F 0C t23.83 | 0F 0C t23.88 | 0F 0C t23.88
spread@20 | 0F 0C t18.38 | - | - | - | - | - | -
uneven@cmd5 | 0F 9C t15.01 | 0F 5C t14.92 | 2F 7C t14.56 | 0F 9C t14.89 | 0F 5C t14.74 | 1F 6C t14.39 | 2F 6C t14.48
uneven@cmd7 | 1F 8C t13.92 | 1F 8C t13.94 | 0F 10C t14.58 | 1F 12C t14.39 | 1F 12C t14.10 | 2F 9C t13.92 | 3F 12C t13.84
blocks@cmd4 | 5F 16C t15.07 | 4F 15C t15.15 | 6F 16C t14.05 | 4F 16C t15.03 | 3F 15C t15.62 | 7F 16C t14.74 | 6F 15C t14.91
step@cmd3 | 6F 7C t12.26 | 5F 6C t12.38 | 4F 4C t12.57 | 5F 5C t12.35 | 6F 6C t12.30 | 5F 6C t12.37 | 5F 5C t12.40
slope@cmd2 | 0F 4C t31.92 | 0F 3C t31.40 | 1F 3C t28.61 | 0F 2C t30.90 | 1F 4C t30.07 | 0F 4C t31.84 | 1F 4C t30.14
slope@cmd4 | 3F 6C t14.71 | 1F 6C t15.24 | 1F 6C t14.64 | 0F 6C t15.48 | 2F 5C t14.96 | 1F 6C t15.06 | 2F 6C t15.70
push@3.5 | 0F 0C t12.45 | 0F 0C t12.45 | 0F 0C t12.45 | 0F 0C t12.46 | 0F 0C t12.45 | 0F 0C t12.47 | 0F 0C t12.45
push@7 | 0F 2C t18.96 | 0F 3C t18.82 | 0F 2C t18.73 | 0F 2C t18.86 | 0F 0C t18.81 | 0F 3C t18.80 | 0F 2C t18.81
turn@0 | 0F 0C v2.94 | 0F 0C v2.94 | 0F 0C v2.94 | 0F 0C v2.93 | 0F 0C v2.94 | 0F 0C v2.93 | 0F 0C v2.94
turn@20 | 0F 0C v3.15 | 0F 0C v3.15 | 0F 0C v3.15 | 0F 0C v3.14 | 0F 0C v3.15 | 0F 0C v3.14 | 0F 0C v3.16
rand@0 | 0F 0C v4.81 | 0F 0C v4.81 | 0F 0C v4.82 | 0F 0C v4.81 | 0F 0C v4.83 | 0F 0C v4.81 | 0F 0C v4.82
rand@20 | 0F 0C v5.20 | 0F 0C v5.19 | 0F 0C v5.21 | 0F 0C v5.18 | 0F 0C v5.21 | 0F 0C v5.20 | 0F 0C v5.18
stop@0 | 0F 0C v5.84 | 0F 0C v5.85 | 0F 0C v5.84 | 0F 0C v5.83 | 0F 0C v5.84 | 0F 0C v5.83 | 0F 0C v5.83
stop@20 | 0F 2C v5.91 | 0F 2C v5.90 | 0F 2C v5.89 | 0F 2C v5.91 | 0F 0C v5.90 | 0F 0C v5.89 | 0F 1C v5.89
cmd@0 | 0F 0C t18.65 | 0F 0C t18.65 | 0F 0C t18.64 | 0F 0C t18.65 | 0F 0C t18.64 | 0F 0C t18.67 | 0F 0C t18.66
cmd@20 | 0F 1C t18.29 | 0F 0C t18.34 | 0F 0C t18.35 | 0F 0C t18.30 | 0F 0C t18.31 | 0F 0C t18.33 | 0F 0C t18.32
side@20 | 0F 0C v4.10 | - | - | - | - | - | -
```

## Attribution: what each change did

| Change (comparison) | Helped | Hurt | Verdict |
|---|---|---|---|
| **Mid-band hold** (E4 vs 43-A) | tracking 0.180 → 0.163 (0 ms), 0.155 → 0.129 (20 ms); gate 0.170 → 0.153 | multi-seed obstacles 17 → 14 (noise level) | **Works.** Recovers about half of the tracking drift. Still short of d1b (0.143), because the hold runs at weight 1 while PPO drifts elsewhere. |
| **Launch package** (E1 vs E4) | grass contacts 18 → **9**; loaded falls 10 → 7; gate gain 4/5 → 5/5; 7 m/s push and 20 ms stop contacts → 0; multi-seed payload 60 → 64 | – | **Robustness gain** (likely from training the stand-then-step launches to 7.2). **The launch dip did not move** (−0.1°). |
| **Leg-motor DR + payload release** (E2 vs E1) | gate slope 21/21, obstacles 13/18 | grass contacts 9 → 19; loaded falls 7 → 10; tracking 0.161 → 0.166 | **No net gain on top of E1.** In plan 43 the same package helped (43-C vs 43-A: loaded falls 10 → 6, grass 19 → 11). Its effect is inconsistent, about at noise level. |
| **Std ×1.3** (E3 vs E2) | loaded falls 10 → 6; grass 19 → 13; gate obstacles 15/18 | sag ×0.7 at 0 ms slower (20.1 vs 19.2 s), multi-seed obstacles 16 → 14 | Mixed; small. |
| **Continuing d1b at all** (43-A vs d1b) | – | tracking 0.143 → 0.180 | The drift the hold now partly prevents. |

## Verdict

- **Speed:** unchanged everywhere. The plan-45 analysis explains why: d1b is at the limit of its gait.
- **Launch dip:** **not fixed** by any arm, including the stand-then-step cohort. It is a robust feature of d1b's gait.
  A fix needs a different approach, such as a launch teacher, posture labels, or fresh exploration at the launch rather
  than fine-tuning.
- **Best arm: E1** (launch package + mid-band hold).
  - Against d1b: grass contacts 17 → 9, loaded falls 12 → 7, multi-seed payload 63 → 64, gate gain 5/5, no new
    falls anywhere, same speed.
  - Costs: tracking 0.143 → 0.161 (0 ms), 0.107 → 0.127 (20 ms), within the 0.20 gate but worse than d1b.
- **Recommendation:** E1 @249 is a modest robustness upgrade over d1b @199 at a small tracking cost. Confirm on 6
  seeds before promoting.
  - If tracking matters more than grass and payload robustness, keep d1b @199.
  - A next step that would keep both: E1's recipe with the mid-band hold weight raised (1 → 3).
