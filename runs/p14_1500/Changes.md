# Changes: p13_3500 → p14_1500

1500 iterations of Phase 14 (`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase14`) warm-started from
`runs/p13_3500/model_3500.pt`. Design notes: `docs/phase14.md` (kept local).

## Summary

| | p13_3500 | p14_1500 |
|---|---|---|
| Warm start | `p8_4400_mirror` | `p13_3500` |
| Run length / this checkpoint | 6000 it, 5.6 h / it 3500 | 2500 it, 2.4 h / it 1500 |
| Sweep passed (114 runs) | 102 | **105** |
| Flat 100 m dash | **5.80 m/s (18.3 s)** | 5.75 m/s (18.5 s) |
| 10 cm step | 0 / 3 | **3 / 3** |
| Payload (C) | 26 / 28 | **27 / 28** |
| Stacked worst case (H) | 3 / 9 | 3 / 9 |
| Action noise (legs) / entropy at this checkpoint | 0.42 / 8.8 | **0.23 / −0.5** |

## What stayed the same

| Item | Value |
|---|---|
| Actor / critic architecture | `MirrorPhaseAdaptiveModel`, MLP `[512, 256, 128]`, 32-d latent, mirror inside the TorchScript |
| Inputs / actions | 1440-dim term-major history (60 × 24) / 16 actions |
| `params/deploy.yaml` | byte-identical (`lin_vel_x` [−1, 9.5] m/s, same gains and limits) |
| Gait clock | `clip(1.6 + 0.4·|vx|, 2.0, 5.2)` Hz |
| Wheels | evaluator contact: condim 6, friction 0.8 / 0.02 / 0.01, rolling 0.005–0.015 |
| Speed exam | raise below 10 % fall chance per 15 s, lower above 20 % / 35 % |
| CaT | tilt / tumbling only, ≤ 0.05 |
| Episodes / envs / seed | 20 s / 4096 / 42 |

## Why this phase

The changes target problems measured in MuJoCo on p13_3500:

| Problem in p13_3500 | Number |
|---|---|
| The wheels can't push past ~3.9 m/s (0.086 m radius × 45 rad/s clip) | wheel torque saturated 99.9 % of the dash |
| The stance narrows while running | axles 0.198 m off the centre line standing, 0.157 m running |
| Front wheels tucked back | front axles at x = +0.08 m (+0.23 m standing); nose-dives into the 10 cm step (0 / 3) |
| Legs near their torque limit | leg torque saturated 73 % |
| Action noise grew during Phase 13 | wheels pinned at the 0.4 cap, entropy 4.4 → 8.8 |
| No training terrain with a sharp full-width edge | heightfield "steps" have 20 cm ramps; the sweep's step is boxes |
| Stacked runs fail 6 / 6 | the stacked payload was never trained |

## What changed in training

### 1. Rewards

| Term | p13_3500 | p14_1500 | What it does / why |
|---|---|---|---|
| `stance_width` (new) | — | **−5** | Each axle ≥ 0.18 m off the centre line while moving (≥ 0.3 m/s commanded). Wider track gives more roll margin and keeps legs apart. |
| `front_support` (new) | — | **−10** | The most-forward *grounded* axle ≥ 0.12 m ahead of the base while moving. Swing legs don't count, so the stroke still sweeps back. Aims to stop nose-dives at edges. |
| `leg_clearance` (new) | — | **−10** | Front-to-rear axle gap ≥ 0.35 m per side. Aims to stop the legs closing on each other. |
| `ride_height` (new) | — | **−20** | Height target by speed: 0.44 m up to 3 m/s, linear to 0.38 m at 6 m/s and above (drop 0.06 m). A lower CoM and a longer stroke at speed; standing height is unchanged. |
| `base_height` | −5 | removed | Replaced by `ride_height`. |
| `self_collision` | −5 | **−10** | Twice the penalty for leg / trunk contact (termination kept). |
| `stance_stroke` | +1.5 | **+2.0** | More reward for the leg sweeping back in stance: above ~3.9 m/s the speed has to come from the legs. |
| `leg_torque_reserve` | −1 | **−1.5** | Keeps the legs further from their torque limit. |
| COT / energy / wheel-brake / joint-torque | half strength for the first stage | **full strength from iteration 0** | The warm start had re-run Phase 13's half-strength stage. |

### 2. Terrain

| Type | p13 share | p14 share | Change |
|---|---|---|---|
| flat | 0.55 | **0.48** | Made room for curbs. |
| random rough (0.5–8 cm) | 0.12 | 0.12 | — |
| **curbs (new)** | — | **0.08** | Full-width box decks 4–12 cm tall with vertical edges, 0.8–2 m long and 0.8–2 m apart, about 3 per tile: the sweep's `step` track. Built from boxes; a 5 cm heightfield version overflowed MuJoCo-Warp's 50-contact limit per pair on the GPU. Code: `xterra_loco/mjlab/terrains/curb_terrain.py`. |
| obstacles (2–10 cm) | 0.07 | 0.07 | — |
| steps (3–10 cm) | 0.07 | **0.05** | Partly replaced by curbs. |
| ridges | 0.06 | 0.06 | — |
| rubble | 0.06 | 0.06 | — |
| washboard | 0.04 | **0.05** | — |
| waves | 0.03 | 0.03 | — |

### 3. Domain randomization and commands

| Item | p13_3500 | p14_1500 | Why |
|---|---|---|---|
| Stacked payload (new event) | — | **15 % of resets:** trunk 8.1 → 14.7–19.1 kg, CoM 5–7 cm into a random corner and 10–14 cm up | The sweep's H group (10 kg corner + pushes + μ + latency) was never trained. |
| Commands near the robot's own speed | 25 % of mid-episode forward segments | **50 %** | More practice at the speed it can actually hold. |
| Pushes, friction, actuator randomization | as Phase 13 | unchanged | — |

### 4. Algorithm and exploration

| Setting | p13_3500 | p14_1500 | Why |
|---|---|---|---|
| Entropy coefficient | 0.002 | **0.0003** | Phase 13's noise grew (entropy 4.4 → 8.8); the bonus outweighed the policy loss. |
| Action noise cap, legs / wheels | 0.5 / 0.4 | **0.35 / 0.25** | Less jitter at speed. |
| Starting noise | Phase 13 end state | moved inside the new caps (legs ≤ 0.315, wheels ≤ 0.225) | No gradient flows through a clamped std. |
| Learning rate | 1e-4 adaptive | 1e-4 adaptive | — |
| Iterations | 6000 | **2500** | Warm start; caps were already at their plateau. |
| Speed limits at start | seeded per type | **carried by terrain name from p13_3500** (flat 7.0 …); curbs start at 4.0 | Resume where Phase 13 stopped. |

### 5. Code (kept local, not in this folder)

| File | Content |
|---|---|
| `xterra_loco/mjlab/terrains/curb_terrain.py` | `HfCurbTerrainCfg`: box curbs tile |
| `xterra_loco/mjlab/tasks/velocity/mdp/phase14.py` | `stance_width14`, `front_support14`, `leg_clearance14`, `ride_height14`, `stacked_payload14` |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase14_env_cfg.py` | env built on Phase 13 with the changes above |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase14_rl_cfg.py` | `Phase14Runner`: limit carry-over by name, std inside caps |
| `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase14_tasks.py` | task registration and `XT14_*` knobs |
| `scripts/train_phase14.sh`, `scripts/test_phase14.py` | launcher; 35 CPU checks |

## Effect

### Training (run means around the iteration)

| Metric | p13 @ 3500 | p14 @ 1500 | p14 @ 2499 |
|---|---|---|---|
| Measured flat dash in training (m/s) | 5.60 | 5.48 | 5.37 |
| Speed limits (flat / others) | 7.0 / 5.75–6.25 | unchanged | unchanged |
| Curbs limit (m/s) | — | 1.08 | 0.8 (floor) |
| Self-collision terminations | 0.13 | 0.13 | 0.11 |
| Fell over | 0.34 | 0.31 | 0.33 |
| Action noise legs / wheels | 0.43 / 0.40 | 0.23 / 0.25 | 0.21 / 0.25 |
| Entropy | 8.8 | −0.5 | −1.7 |
| `stance_width` / `front_support` reward | — | −0.27 / −0.50 | −0.26 / −0.53 (no improvement) |

### Scenario sweep (114 runs, 9.5 m/s stick)

| Group | p13_3500 | p14_1500 |
|---|---|---|
| A dash | 4 / 4 (flat 5.80, uneven 4.93) | 4 / 4 (flat 5.75, uneven 4.76) |
| B control | 11 / 11 | 11 / 11 |
| C payload | 26 / 28 | **27 / 28** |
| D push | 23 / 23 | 23 / 23 |
| E terrain | 14 / 18 | **16 / 18** |
| F friction | 10 / 10 | 10 / 10 |
| G sim2real | 11 / 11 | 11 / 11 |
| H stacked | 3 / 9 | 3 / 9 |
| **All** | 102 / 114 | **105 / 114** |

| Run | p13_3500 | p14_1500 |
|---|---|---|
| `step_10cm` ×3 | fell ×3 (trunk contact) | **passed ×3** |
| `blocks_10cm_s2` | self-collision | **passed** |
| `m25_x+7` | too slow (timeout) | **passed** |
| `blocks_10cm_s0` | passed | fell (one front wheel hits a block face, 8.5 kN) |
| `mixed_s0` | passed | fell (trunk contact on a step deck after blocks) |
| `m25_corner` | too slow (timeout) | fell (roll) |
| `stack_uneven` / `stack_bars` ×6 | fail | fail (calf touches its own hip as the robot goes down) |

### Stance, measured from the logged joints (flat 100 m dash)

| | Standing | p13_3500 | p14_1500 |
|---|---|---|---|
| Wheel distance from the centre line | 0.198 m | 0.124 m | 0.115 m |
| Front wheels ahead of the base | +0.229 m | +0.068 m | +0.064 m |
| Closest front-wheel gap | — | 7.1 cm | 7.0 cm |
| Leg-to-leg contact in any run | — | none | none |

## Not fixed in this checkpoint (next phase)

| Issue | Evidence | Planned fix |
|---|---|---|
| Stance terms ignored | rewards flat over the whole run; stance even 1 cm narrower | turn width / front support into CaT constraints instead of penalties |
| Sharp single-wheel impacts | blocks / mixed seed 0 falls; obstacles tile is a 20 cm-cell heightfield (ramped edges) | box-built blocks tile like the sweep's (30–60 cm, 5–10 cm, sharp) and a wheel-impact-force penalty |
| Knee over-fold in stacked runs | `FL_calf ↔ FL_hip` contact in all 6 H failures | calf–hip clearance limit; more stacked training on bars / uneven |
| No speed gain | caps never moved; wheel torque saturated ~100 % | stride / clock changes; test a lower deploy limit |
| Large checkpoint variance | 57–105 passes between checkpoints | pick by sweep; sweep 1300–1700 |
