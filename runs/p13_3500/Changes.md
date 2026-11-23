# Changes: p8_4400_mirror → p13_3500

3500 iterations of Phase 13 (`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase13`) warm-started from
`runs/p8_4400_mirror/model_4400_mirror.pt`. Design notes: `docs/phase13.md` (kept local). The next model,
`p14_1500`, is described in `runs/p14_1500/Changes.md`.

## Summary

| | p8_4400_mirror | p13_3500 |
|---|---|---|
| Warm start | `p8_4400` (+ mirror wrapper, no training) | `p8_4400_mirror` |
| Run length / this checkpoint | 8000 it (Phase 8) / it 4400 | 6000 it, 5.6 h / it 3500 |
| Sweep passed (114 runs) | 98 (at its 9.0 limit) | **102** |
| Flat 100 m dash | 3.16 m/s at 9.0 stick, 4.76 at 6.0 | **5.80 m/s (18.3 s)** |
| Uneven 4 / 8 cm | 4.38 / 3.94 (at 6.0) | **5.26 / 4.71** |
| Bars / blocks 10 cm passed | 0 / 3, 0 / 3 (at 9.0) | **3 / 3, 2 / 3** |
| Step 10 cm passed | **3 / 3** | 0 / 3 |
| Self-collision runs | **3** | 6 |

## What stayed the same

| Item | Value |
|---|---|
| Actor / critic architecture | `MirrorPhaseAdaptiveModel`, MLP `[512, 256, 128]`, 32-d latent, mirror inside the TorchScript |
| Inputs / actions | 1440-dim term-major history (60 × 24) / 16 actions |
| Gains, action scales, joint limits | unchanged (README: do not change) |
| Algorithm | `AdaptivePPO`: CaT, extrinsics regression, mirror data augmentation, adaptive-KL LR |
| Seed / envs | 42 / 4096 |

## Why this phase

| Problem in p8_4400_mirror / Phase 12 | Number |
|---|---|
| Out of distribution above its training speed | 3.16 m/s held at a 9.0 m/s stick (4.76 at 6.0) |
| Trained without rolling resistance | read ~1 m/s too fast against the evaluator's wheels |
| Hard unscored terrain held speed down | 13 terrain types incl. slopes, stairs, perlin hills; flat only 0.14 |
| Strict speed exam kept limits at the floor | Phase 12 from scratch stalled at ~3.5–4 m/s |
| Wheel action noise stuck above its cap | wheel std 0.85–1.03 against a 0.4 cap (no gradient through the clamp) |

## What changed in training

### 1. Rewards

| Term | p8_4400_mirror | p13_3500 | What it does / why |
|---|---|---|---|
| `stance_stroke` (new) | — | **+1.5** | Signed reward for the stance leg sweeping back. Above ~3.9 m/s (wheel 0.086 m × 45 rad/s) the speed has to come from the legs. |
| `easy_sprint` (new) | — | **+2.0** | Extra speed reward on easy terrain. |
| `swing_protraction` (new) | — | **+0.75** | Swing leg reaches forward: longer stride. |
| `wheel_air_time` (new) | — | +1.0 | Clean wheel lift in swing. |
| `leg_torque_reserve` (new) | — | **−1** | Torque above 90 % of the motor bound. |
| `leg_speed_reserve` (new) | — | **−1** | Joint speed above 85 % of no-load speed. |
| `joint_pos_limits` | −1 | **−3** | Stay away from joint limits. |
| `no_wheel_down` (new) | — | −0.5 | No flight phase with all wheels in the air. |
| `self_collision` | −1 | **−5** (+ new termination) | Leg / trunk contacts end the episode. |
| `termination_penalty` (new) | — | **−200** | A fall costs more than any speed gain. |
| `wheel_brake` (new) | — | −0.0015 | No wheel braking against the motion. |
| `wheel_overspeed` (new) | — | −0.005 | Wheel speed beyond the 45 rad/s clip. |
| `gait_imitation` | +3.0 | **+0.75** | Looser trot reference, so the stride can grow. |
| `gait_clock_contact` | +1.0 | +0.5 | Same reason. |
| `energy_eff` | +1.0 | +0.75 | Less weight on energy at top speed. |
| `cot_excess` | −0.1 | **−0.15** | Cost of transport above the target. |
| `joint_torques` | −2e-5 | −1e-5 | Replaced by the threshold penalties above. |
| Penalty staging (new) | — | COT / energy / brake / torque at half strength in the first stage | Let speed come first. |

### 2. Terrain

| Type | p8m share | p13 share | Change |
|---|---|---|---|
| flat | 0.14 | **0.55** | Most of the score is the dash. |
| random rough (0.5–8 cm) | 0.10 | 0.12 | Up to the sweep's 8 cm. |
| obstacles (2–10 cm) | 0.09 | 0.07 | — |
| steps (3–10 cm) | 0.08 | 0.07 | — |
| ridges | 0.05 | 0.06 | — |
| rubble | 0.06 | 0.06 | Kept at the user's request. |
| washboard | 0.06 | 0.04 | — |
| waves | 0.07 | 0.03 | — |
| slopes, inverse slopes, side slopes | 0.07 + 0.07 + 0.06 | **removed** | Not in the sweep. |
| stairs | 0.08 | **removed** | Not in the sweep. |
| perlin hills | 0.07 | **removed** | Not in the sweep. |

All heights top out at the sweep's 8–10 cm.

### 3. Robot contact and randomization

| Item | p8_4400_mirror | p13_3500 | Why |
|---|---|---|---|
| Wheel contact | default | **evaluator wheels:** condim 6, friction 0.8 / 0.02 / 0.01, solimp width 0.001 | Train on what is scored. |
| Rolling resistance (new event `wheel_rolling`) | none | **0.005–0.015 per robot** | Phase 8 read ~1 m/s too fast. |
| Running start (new event) | — | some episodes start at speed | Practice at the top of the range. |
| Episode length | 30 s | **20 s** | More resets per iteration. |

### 4. Curriculum and commands

| Item | p8_4400_mirror | p13_3500 | Why |
|---|---|---|---|
| Speed exam | strict | **loose:** raise below 10 % fall chance per 15 s run, lower above 20 %, hard drop above 35 % | Safety is checked by the sweep instead. |
| Start limits | Phase 8 limits (flat 3.6) | seeded per type (flat 4.25, rough 3.75, …); maximum flat 9.5, rough 9.0, others 8.0 | Evaluator wheels cost ~1 m/s. |
| Gait clock maximum | 4.0 Hz | **5.2 Hz** | Room for a faster stride. |

### 5. Algorithm and exploration

| Setting | p8_4400_mirror | p13_3500 | Why |
|---|---|---|---|
| Learning rate | 1e-5 | **1e-4** (adaptive KL 0.01) | Warm start needs to move. |
| Entropy coefficient | 0.001 | 0.002 | More exploration for the new terrain. (Too high in hindsight: see below.) |
| Action noise cap, legs / wheels | 0.4 | **0.5 / 0.4** | Separate caps. |
| Starting noise | wheel std 0.85–1.03 (above the cap) | **moved inside the caps** | No gradient flows through a clamped std. |
| CaT cap | 0.5 | **0.05** | Larger CaT made policies stall at 2–3.5 m/s. |
| Iterations | 8000 | 6000 | — |

## Effect

### Scenario sweep (114 runs)

| Group | p8m at 9.0 | **p13_3500** |
|---|---|---|
| A dash | — | 4 / 4 (flat 5.80, uneven 4.93) |
| C payload | 24 / 28 | **26 / 28** |
| E terrain | — | 14 / 18 |
| H stacked | 3 / 9 | 3 / 9 |
| **All** | 98 / 114 | **102 / 114** |

| Scenario (held m/s) | p8m at 9.0 | p8m at 6.0 | **p13_3500** |
|---|---|---|---|
| Flat dash | 3.16 | 4.76 | **5.80** |
| Uneven 4 cm | 3.04 | 4.38 | **5.26** |
| Uneven 8 cm | 2.98 | 3.94 | **4.71** |
| Bars 10 cm | 3.03 (0 / 3) | 3.11 (3 / 3) | **3.58 (3 / 3)** |
| Blocks 10 cm | 3.26 (0 / 3) | 3.81 (2 / 3) | **4.93 (2 / 3)** |
| Step 10 cm | 3.03 (3 / 3) | 3.58 (3 / 3) | 4.07 **(0 / 3)** |
| Mixed | 3.05 | 4.11 | **5.36** |

### Other checkpoints of the same run

| Checkpoint | Passed | Flat dash |
|---|---|---|
| 1000 | 94 / 114 | 5.58 |
| **3500** | **102 / 114** | **5.80** |
| 4000 | 99 / 114 | 5.42 |
| 5999 | 91 / 114 | 5.75 |

## Seen in the run (not fixed in this checkpoint; addressed in Phase 14)

| Issue | Evidence | Phase 14 response |
|---|---|---|
| Speed limits plateaued | caps stopped at iteration ~2500 (flat 7.0) while measured flat speed stayed ~5.5 m/s | raise the robot, not the limits: stance, ride height, stroke |
| Action noise rose | wheels back at the 0.4 cap, entropy 4.4 → 8.8 | entropy 0.0003, caps 0.35 / 0.25 |
| Self-collision grew after iteration 4500 | later checkpoints sweep worse | self-collision −10, stance width / leg clearance terms |
| 10 cm step fails 3 / 3 | trunk hits the deck at ~4 m/s | box-built curbs tile |
| Stacked runs on uneven / bars fail 6 / 6 | falls with self-collision | stacked payload on 15 % of resets |
