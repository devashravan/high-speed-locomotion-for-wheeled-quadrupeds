# Changes: p15_1000 → p16_1000

1000 iterations of Phase 16 (`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16`) warm-started from `p15_1000`
(Phase 15 iteration 1000). Design notes: `docs/phase16.md` (kept local).

`p15_1000` is not in this repository; `runs/p15_1500` is from the same Phase 15 run. For comparison with it:

| | p15_1500 | p16_1000 |
|---|---|---|
| Sweep passed (107, no 25 kg) | 100 | 100 |
| Flat 100 m dash | 5.43 m/s (19.9 s) | **5.54 m/s (19.0 s)** |
| Mean held speed, A / C / D / E / F / G / H | 4.52 / 4.67 / 4.72 / 4.03 / 5.01 / 5.24 / 4.23 | **4.93 / 4.77 / 4.89 / 4.21 / 5.40 / 5.59 / 4.50** |
| Runs with self-collision (114) | 3 | 3 |

## Summary

| | p15_1000 | p16_1000 |
|---|---|---|
| Warm start | `p14_1500` | `p15_1000` |
| Run length / this checkpoint | 2000 it, 2.2 h / it 1000 | 5000 it, 6.0 h / it 1000 (1 h 21 min) |
| Sweep passed (107, no 25 kg) | **101** | 100 |
| Flat 100 m dash | 5.26 m/s (20.0 s) | **5.54 m/s (19.0 s)** |
| Mean held speed, groups A / C / D / E / F / G / H | 4.71 / 4.67 / 4.67 / 4.12 / 5.11 / 5.34 / 4.08 | **4.93 / 4.77 / 4.89 / 4.21 / 5.40 / 5.59 / 4.50** |
| Runs with self-collision (114) | 6 | **3** |
| Hip \|q\| by speed band | 0.04–0.13 rad | **0.04–0.10 rad** |
| Action noise (mean) / entropy at this checkpoint | 0.20 / −3.3 | 0.21 / −2.0 |

## What stayed the same

| Item | Value |
|---|---|
| Actor / critic architecture | `MirrorPhaseAdaptiveModel`, MLP `[512, 256, 128]`, 32-d latent, mirror inside the TorchScript |
| Inputs / actions | 1440-dim term-major history (60 × 24) / 16 actions |
| `params/deploy.yaml` | byte-identical (`lin_vel_x` [−1, 9.5] m/s, same gains and limits) |
| Gait clock | `clip(1.6 + 0.4·|vx|, 2.0, 5.2)` Hz |
| Wheels | evaluator contact: condim 6, friction 0.8 / 0.02 / 0.01, rolling 0.005–0.015 |
| Posture terms | `hip_zero` −4, `lateral_gap` −10, `knee_fold` −10, `wheel_impact` −1, stance CaT, ride height at stance height |
| Speed exam | raise below 10 % fall chance per 15 s, lower above 20 % / 35 % |
| Episodes / envs / seed | 20 s / 4096 / 42 |

## Why this phase

p15_1000 passed the posture gate but lost speed. The 100 m flat dash at a 9.5 m/s stick:

| | p13_3500 | p14_1500 | p15_1000 |
|---|---|---|---|
| Speed (m/s) | 5.85 | 5.81 | **5.28** |
| Wheel speed | 38 rad/s, at the clip | same | same |
| Speed from rolling alone | 3.3 m/s | 3.3 | 3.3 |
| Legs near their limit | 76 % | 70 % | **40 %** |
| Stride rate | 4.3 Hz | 4.4 | 4.1 |

- **Rolling tops out at 3.3 m/s** (45 rad/s clip × 0.086 m). Everything above that comes from the legs sweeping a
  grounded wheel back.
- **Phase 15 held the legs back:**
  - the leg-drive rewards started only at 3.8 m/s;
  - the front wheels were capped at 5 cm behind the hip at every instant, which cut off the back half of each
    push;
  - leg exploration shrank all run (noise 0.21 → 0.15, entropy −1.0 → −5.3).
- **Stacked payload diagnosis** (p15_1000, 10 cm bars, factor by factor): the 10 kg corner payload alone knocks it
  over at 8.3 m; everything except the payload gets to 14.3 m. Phase 15 drew payloads on 25 % of resets and bars
  on 6 % of tiles, so the two seldom met.
- **Team decision (24 Nov):** nothing above 10 cm and no payload above 20 kg in training, because those runs made
  the model worse. The sweep is scored without the 25 kg runs.

## What changed in training

### 1. Speed

| Term / setting | p15_1000 | p16_1000 | What it does / why |
|---|---|---|---|
| Leg drive (`stance_stroke`, `swing_protraction`, `wheel_air_time`) starts at | 3.8 m/s | **3.3 m/s** | The legs push as soon as rolling runs out. |
| `stance_stroke` weight | +2.0 | **+2.5** | More reward for sweeping the grounded wheel back. |
| `behind_hip` (instant rule, and its CaT) | front axle ≤ 5 cm behind its hip at every speed | 5 cm up to 4.5 m/s, **12 cm from 5.5 m/s** | Lets a push finish behind the hip at top speed. |
| `front_avg` (new) | — | **−10** | Average over the stride (grounded steps, 0.4 s EMA): the front axle ≤ 5 cm behind its hip. Keeps "wheels under the front of the body" as an average. |
| `touchdown_reach` (new) | — | **+3** | Pays where a front wheel lands ahead of its hip (up to 15 cm), per step, from 3.3 m/s. A long push must start ahead of the hip. |
| Terrain mix | full mix all run | **sprint mix (flat 0.70) to it 1500**, blended to the full mix by 2000 | Hard tiles and payloads pulled top speed down in every phase. This checkpoint was trained on the sprint mix. |

### 2. Deployability

| Term | p15_1000 | p16_1000 | Why |
|---|---|---|---|
| `body_level` deadband | 2° | **1° below 1.5 m/s**, 2° from 2.5 m/s | Level body at walking speed (review meeting). |

### 3. Domain randomization and terrain (team decision)

| Item | p15_1000 | p16_1000 | Why |
|---|---|---|---|
| Tallest feature on any tile | 12 cm (curbs, blocks) | **10 cm** (every tile clipped; curbs 4–10, blocks 5–10 cm) | Team decision. |
| Payload mass | 6–25 kg | **6–20 kg** | Team decision. |
| Payload draw | 25 % of resets anywhere | 25 % on easy tiles, **50 % on rough tiles** (ridges, obstacles, blocks, rubble, curbs, steps) | Payload on bars was the stacked-run failure. |
| Pushes, friction, actuator randomization | as Phase 15 | unchanged | — |

### 4. Algorithm and exploration

| Setting | p15_1000 | p16_1000 | Why |
|---|---|---|---|
| Entropy coefficient | 0.0003 | **0.0005** | Phase 15's exploration collapsed. |
| Leg action noise | cap 0.35, no floor | **floor 0.20**, cap 0.35 | Keeps the legs exploring for speed. |
| Learning rate | 1e-4 adaptive | 1e-4 adaptive | — |
| Iterations | 2000 | **5000** (this checkpoint: 1000) | — |
| Speed limits at start | carried by name from p14_1500 | **carried by name from p15_1000** | Resume where Phase 15 stopped. |

### 5. Code (kept local, not in this folder)

| File | Content |
|---|---|
| `xterra_loco/mjlab/tasks/velocity/mdp/phase16.py` | `behind_hip16`, `front_avg16`, `touchdown_reach16`, `body_level16`, `cat16`, `sweep_payload16`, `terrain_sampler16` |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase16_env_cfg.py` | env built on Phase 15 with the changes above; 10 cm cap on every tile |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase16_rl_cfg.py` | `Phase16Runner`: limit carry-over by name, leg noise floor |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase16_tasks.py` | task registration and `XT16_*` knobs |
| `scripts/train_phase16.sh`, `scripts/test_phase16.py` | launcher; 31 CPU checks |

## Effect

### Training (50 iterations before each checkpoint)

| Metric | p16 @ 1000 | p16 @ 2500 | p16 @ 5000 |
|---|---|---|---|
| Measured flat dash in training (m/s) | 5.28 | 5.20 | 5.22 |
| Flat falls per 15 s run | 1.4 % | 1.0 % | 3.3 % |
| Falls, all 10 types | 8.8 % | 7.1 % | 12.5 % |
| Self-collision terminations | 0.07 | 0.09 | 0.24 |
| `stance_stroke` reward | 1.21 | 1.06 | 1.00 |
| `hip_zero` reward | −0.13 | −0.13 | **−0.29** |
| CaT violations | 3.6 % | 3.5 % | 7.2 % |
| Terrain mix | sprint | full | full |

After the full mix arrived, the policy gave up leg push for stability. After iteration 3400 the hip angle drifted.

### Scenario sweep (9.5 m/s stick, 107 runs without 25 kg)

| Group | p15_1000 | p16_1000 |
|---|---|---|
| A dash | 4 / 4 (flat 5.26, uneven 4.53) | 4 / 4 (flat **5.54**, uneven **4.73**) |
| B control | 11 / 11 | 11 / 11 |
| C payload 10–20 kg | 21 / 21 | 21 / 21 |
| D push | 23 / 23 | 23 / 23 |
| E terrain | **18 / 18** | 17 / 18 |
| F friction | 10 / 10 | 10 / 10 |
| G sim2real | 11 / 11 | 11 / 11 |
| H stacked | 3 / 9 | 3 / 9 |
| **All** | **101 / 107** | 100 / 107 |

| Run | p15_1000 | p16_1000 |
|---|---|---|
| `blocks_10cm_s1` | passed | fell at 58 m (trunk contact) |
| `stack_uneven` ×3 | fell ×3 (roll / trunk contact) | 2 brief self-contacts (0.02–0.04 s), 1 fall |
| `stack_bars` ×3 | fell ×3 (pitch) | fell ×3 (pitch, within 5–6 m) |

### Posture, measured from the logged joints (flat and control runs)

| | p15_1000 | p16_1000 |
|---|---|---|
| Pitch, 0–0.3 / 0.3–1.5 / above 4.5 m/s | 2.5° / 2.5° / 0.6° | 2.2° / 3.6° / 2.4° |
| Hip \|q\|, slow → fast | 0.04 → 0.13 rad | 0.04 → 0.10 rad |
| Front axle vs hip above 4.5 m/s | −8.0 cm | −9.5 cm (allowance at speed 12 cm) |
| Closest wheel gap, slow / fast | 0.21 / 0.13 m | 0.27 / 0.14 m |

## Not fixed in this checkpoint (next phase)

| Issue | Evidence | Planned fix (Phase 17) |
|---|---|---|
| Trained on a leg motor weaker than the real one | measured o40 curve: 27.5 Nm at 15 rad/s against 8.5 in the sim; 0 Nm above 19 rad/s in the sim | measured curve in training (chord fit: 38.71 Nm cap, 0 at 24.3 rad/s) |
| Stacked runs fail 6 / 6 | pitch-over on bars with legs saturated 36 % of the time | stronger motors; payload 60 % on rough tiles, 80 % at a corner, up to +16 cm; pushes every 3–6 s; friction redrawn per episode |
| No speed above ~5.6 m/s | leg push fades as stability grows | `top_speed` reward above 5 m/s; leg-torque margin and front-support penalty 60 % lighter at fast commands only |
| Push recovery / line holding (latest evaluator) | 4 runs | more frequent pushes in training |
| Yaw at speed | 59 % of the commanded rate at 4 m/s | not yet addressed |
| Late checkpoints degrade | hip angle doubles after 3400; 2500 gets stuck in 35 runs | 3000-iteration runs; pick by sweep |
