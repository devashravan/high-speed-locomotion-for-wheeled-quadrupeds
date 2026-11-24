# Changes: p14_1500 → p15_1500

1500 iterations of Phase 15 (`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase15`) warm-started from
`runs/p14_1500/model_1500.pt`. Design notes: `docs/phase15.md` (kept local).

## Summary

| | p14_1500 | p15_1500 |
|---|---|---|
| Warm start | `p13_3500` | `p14_1500` |
| Run length / this checkpoint | 2500 it, 2.4 h / it 1500 | 2000 it, 2.3 h / it 1500 |
| Sweep passed (114 runs) | 105 | **107** |
| Sweep passed (107, no 25 kg) | 99 | **100** |
| Flat 100 m dash | **5.75 m/s (18.5 s)** | 5.43 m/s (19.9 s) |
| Payload (C) | 27 / 28 | **28 / 28** |
| 10 cm blocks / mixed | 2 / 3, 2 / 3 | 2 / 3, **3 / 3** |
| Runs with self-collision | 6 | **3** |
| Hip \|q\| above 3 m/s | 0.24 rad | **0.09–0.13 rad** |
| Front axle vs its hip above 3 m/s | 16 cm behind | **9–12 cm behind** |
| Pitch at 0–1.5 m/s | +4 to +5° | **+2.8–2.9°** |

## What stayed the same

| Item | Value |
|---|---|
| Actor / critic architecture | `MirrorPhaseAdaptiveModel`, MLP `[512, 256, 128]`, 32-d latent, mirror inside the TorchScript |
| Inputs / actions | 1440-dim term-major history (60 × 24) / 16 actions |
| `params/deploy.yaml` | byte-identical (`lin_vel_x` [−1, 9.5] m/s, same gains and limits) |
| Gait clock | `clip(1.6 + 0.4·|vx|, 2.0, 5.2)` Hz |
| Wheels | evaluator contact: condim 6, friction 0.8 / 0.02 / 0.01, rolling 0.005–0.015 |
| Curbs, pushes, friction, actuator randomization | as Phase 14 |
| Entropy / noise caps | 0.0003 / legs 0.35, wheels 0.25 |
| Episodes / envs / seed | 20 s / 4096 / 42 |

## Why this phase

XTerra's review meeting (23 Nov) put a **deployability gate** before speed and COT. In simulation a policy must
first show:
- a level body near stance height;
- hips at 0;
- wheels under the front of the body;
- a safe gap between legs;
- smooth motion and command tracking.

Measured on p14_1500 (sweep runs, all groups):

| | Standing | 0–1.5 m/s | above 3 m/s | Review item |
|---|---|---|---|---|
| Body pitch (+ = nose down) | 2.1° after settling | **+4 to +5°** | −0.7° | leaning forward |
| Front wheel vs its hip (x) | +0.005 m | ≈ 0 | **0.16 m behind** | wheels behind the hips |
| Hip ab/adduction \|q\| (mean / 95th pct) | 0 | 0.05–0.09 / 0.19 rad | **0.24 / 0.36 rad** | keep the hip joint at 0 |
| Wheels off the centre line | 0.198 m | 0.19–0.21 m | **0.12 m** | legs too close |
| Front wheel-to-wheel gap (2nd pct) | 0.34 m | 0.22–0.27 m | **0.08 m** | leave a safe gap |

p14_1500's 9 sweep failures:

| Run | Root cause |
|---|---|
| `blocks_10cm_s0`, `mixed_s0` | one front wheel hit a block face at ~4 m/s (8.5 kN). The training obstacles were a heightfield with ramped edges, never a vertical face. |
| `stack_uneven` ×3, `stack_bars` ×3 | Phase 14's stacked event moved only about half the sweep's whole-robot CoM shift. The calf touched its own hip as the robot went down. |
| `m25_corner` | trained payload stopped at +10 kg |

## What changed in training

### 1. Deployable posture (review meeting)

| Term | p14_1500 | p15_1500 | What it does / why |
|---|---|---|---|
| `body_level` (new) | — | **−5** | \|pitch\| + \|roll\| beyond 2° costs 5 per rad. Phase 14's squared-gravity term charged only 0.008 for 5°. |
| `ride_height` drop | 6 cm at speed | **0** | Ride height held at the stance height (0.44 m) at every speed. |
| `hip_zero` (new) | L1 −0.1 | **−4, squared** | Hips at 0 at every speed; a hip at 0 keeps the track at 0.40 m. |
| `behind_hip` (new) | — | **−10** | Grounded front axle ≤ 5 cm behind its hip, rear ≤ 15 cm. |
| `lateral_gap` (new) | — | **−10** | FL–FR and RL–RR axle distance ≥ 0.32 m at every speed. |
| Stance CaT (new) | tilt / tumbling only | **+ hip > 0.30 rad, front axle 10–20 cm behind hip, gap < 0.28 m** (0.03 each, ramped over 300 it; cap 0.06) | Hard limits on top of the penalties. |
| `action_rate`, `smoothness` relaxed above 3.6 m/s | 80 % | **40 %** | Smooth joints at speed. |
| Leg drive (stroke, protraction, air time) starts at | 3.0 m/s | **3.8 m/s** | Roll in the stance pose up to the wheels' own limit. The review flagged "heavy leg use when only following 4 m/s". |
| Stance terms (`stance_width`, `leg_clearance`) apply from | 0.3 m/s | **0.05 m/s** | — |

### 2. Sweep failures

| Item | p14_1500 | p15_1500 | Aimed at |
|---|---|---|---|
| **`blocks` tile (new, box-built)** | — | **8 %**: 0.3–0.6 m boxes with vertical faces, 5 → 12 cm by difficulty, about 310 per tile | blocks, mixed |
| `wheel_impact` (new) | — | **−1**: each wheel's contact force above 700 N pays (F − 700) / 700, capped at 10 | blocks, mixed; the review's "large contact forces" |
| Payload | Phase 14 stacked event (trunk CoM only), 15 % | **the sweep's own model** on 25 % of resets: 6–12 kg (70 %) or 12–25 kg (30 %); whole-robot CoM moved like the sweep, 60 % to a corner (±5–7 cm, +10–14 cm up) | stacked ×6, m25_corner |
| `knee_fold` (new) | — | **−10**: each calf past −2.55 rad (limit −2.8) | stacked ×6 |

### 3. Terrain

| Type | p14 share | p15 share |
|---|---|---|
| flat | 0.48 | **0.45** |
| random rough | 0.12 | 0.12 |
| **blocks (new)** | — | **0.08** |
| curbs | 0.08 | **0.07** |
| obstacles | 0.07 | **0.05** |
| ridges | 0.06 | 0.06 |
| rubble | 0.06 | 0.06 |
| steps | 0.05 | **0.04** |
| washboard | 0.05 | **0.04** |
| waves | 0.03 | 0.03 |

### 4. Algorithm

| Setting | p14_1500 | p15_1500 |
|---|---|---|
| Iterations | 2500 | **2000** (this checkpoint: 1500) |
| Speed limits at start | carried by name from p13_3500 | **carried by name from p14_1500**; blocks start at 3.0 |
| CaT cap | 0.05 | **0.06** |

### 5. Code (kept local, not in this folder)

| File | Content |
|---|---|
| `xterra_loco/mjlab/terrains/block_terrain.py` | `BoxBlocksTerrainCfg`: box-built blocks tile |
| `xterra_loco/mjlab/tasks/velocity/mdp/phase15.py` | `body_level15`, `hip_zero15`, `behind_hip15`, `lateral_gap15`, `cat15`, `wheel_impact15`, `knee_fold15`, `sweep_payload15` |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase15_env_cfg.py` | env built on Phase 14 with the changes above |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase15_rl_cfg.py` | `Phase15Runner`: limit carry-over by name |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase15_tasks.py` | task registration and `XT15_*` knobs |
| `scripts/train_phase15.sh`, `scripts/test_phase15.py` | launcher; 43 CPU checks |

## Effect

### Training (50 iterations before each checkpoint)

| Metric | p15 @ 1000 | p15 @ 1500 |
|---|---|---|
| Measured flat dash in training (m/s) | 5.10 | 5.08 |
| Flat falls per 15 s run | 2.0 % | 2.3 % |
| Self-collision terminations | 0.14 | 0.11 |
| `hip_zero` reward | −0.18 | −0.15 |
| CaT violations | 6.6 % | 7.0 % |
| Speed limits flat / blocks / curbs | 6.5 / 3.0 / 2.25 m/s | 6.5 / 2.75 / 2.25 m/s |
| Action noise / entropy | 0.20 / −3.3 | 0.19 / −4.3 |

By the end of the run the entropy had fallen to −5.3, and the measured speed sagged after iteration 1400.

### Scenario sweep (114 runs, 9.5 m/s stick)

| Group | p14_1500 | p15_1500 |
|---|---|---|
| A dash | 4 / 4 (flat 5.75, uneven 4.76) | 4 / 4 (flat 5.43, uneven 4.22) |
| B control | 11 / 11 | 11 / 11 |
| C payload | 27 / 28 | **28 / 28** |
| D push | 23 / 23 | 23 / 23 |
| E terrain | 16 / 18 | **17 / 18** |
| F friction | 10 / 10 | 10 / 10 |
| G sim2real | 11 / 11 | 11 / 11 |
| H stacked | 3 / 9 | 3 / 9 |
| **All** | 105 / 114 | **107 / 114** |

| Run | p14_1500 | p15_1500 |
|---|---|---|
| `blocks_10cm_s0` | fell (one front wheel hits a block face) | **passed** |
| `mixed_s0` | fell (trunk contact) | **passed** |
| `m25_corner` | fell (roll) | **passed** |
| `blocks_10cm_s2` | passed | fell (trunk contact) |
| `stack_uneven` / `stack_bars` ×6 | fail | fail (with p15_1000, the 10 kg corner payload alone knocks it over on bars) |

### Checkpoints of the same run (114 runs)

| 600 | 800 | 1000 | 1200 | 1400 | **1500** | 1600 | 1999 |
|---|---|---|---|---|---|---|---|
| 100 | 102 | 107 | 103 | 103 | **107** | 104 | 103 |

p15_1000 also passed 107 runs and passes every terrain run. p15_1500 is faster on the flat (5.43 against 5.26 m/s),
passes all 28 payload runs and has half the self-collisions.

## Not fixed in this checkpoint (next phase)

| Issue | Evidence | Planned fix (Phase 16) |
|---|---|---|
| Speed lost | flat 5.75 → 5.43 m/s; legs near their limit 70 % → 40 % (at p15_1000) | leg drive from 3.3 m/s; front rule relaxed at speed but kept as a stride average; touchdown reach; sprint-first terrain mix |
| Exploration collapsed | entropy −1.0 → −5.3, leg noise 0.21 → 0.15 | leg noise floor 0.20, entropy 0.0005 |
| Stacked runs fail 6 / 6 | payload on bars alone knocks p15_1000 over | payload 50 % on rough tiles |
| Front axle 9–12 cm behind the hip at speed (target 5 cm) | posture check | the stride-averaged rule |
| Features above 10 cm and 25 kg made training worse | team decision | cap every tile at 10 cm, payload ≤ 20 kg |

Phase 16 was warm-started from p15_1000 (this run's iteration 1000), not from this checkpoint.
