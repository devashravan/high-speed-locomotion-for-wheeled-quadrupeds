# Phase 15: deployable posture, blocks and the sweep's payload, from p14_1500

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase15` · launcher `scripts/train_phase15.sh` ·
checks `scripts/test_phase15.py` · logs `logs/him_rsl_rl/mjlab/dhav1w/phase15/`

Warm-started from `runs/p14_1500/model_1500.pt` (105 / 114 in the scenario sweep) and built on the Phase 14 env.
The deploy contract is unchanged:
- a blind 60 × 24 input and 16 actions;
- one TorchScript file that runs its own gait clock and the left/right mirror.

XTerra's review meeting set the order of priorities. A policy must first pass a **deployability gate** in
simulation: stable posture, no self-collision, no erratic motion, and it follows commands. Only after that do speed
and COT rank teams. So this phase trades some speed for posture.

## Why

### A. What the review flagged, measured on p14_1500 (sweep runs, all groups)

| | Standing | 0–1.5 m/s | above 3 m/s | Review item |
|---|---|---|---|---|
| Body pitch (+ = nose down) | 0° geometric, 2.1° after settling | **+4 to +5°** | −0.7° | leaning forward / unstable posture |
| Front wheel vs its hip (x) | under it (+0.005 m) | ≈ 0 | **0.16 m behind** | "wheels behind the hips", "front wheels at the CoM" |
| Front wheel ahead of the whole-robot CoM | 0.26 m | 0.22–0.26 m | **0.10 m** | nose-dive risk |
| Rear wheel x (hip at −0.224) | −0.31 m | −0.24 m | −0.45 m | wheels behind the hips |
| Hip ab/adduction \|q\| (mean / 95th pct) | 0 | 0.05–0.09 / 0.19 rad | **0.24 / 0.36 rad** | "keep the hip-side joint at 0" |
| Wheels off the centre line | 0.198 m | 0.19–0.21 m | **0.12 m** | legs too close |
| Front wheel-to-wheel gap (2nd pct) | 0.34 m | 0.22–0.27 m | **0.08 m** | "wheels about to touch at 2 or 4 m/s"; leave a safe gap |
| Ride height | 0.44 m | 0.44 m | 0.45 m (Phase 14 asked for 0.38) | "base too low", "large height changes" |

Why Phase 14 didn't fix these terms:
- `flat_orientation` penalizes squared gravity, so 5° of pitch costs only about 0.008.
- The hip term was an L1 penalty at −0.1.
- `action_rate` and `smoothness` were relaxed by 80 % above 3 m/s.
- The leg-drive rewards started at 3.0 m/s, below the wheels' own 3.87 m/s limit, so the legs worked hard already at
  3–4 m/s. The review flagged this as "heavy leg use when only following 4 m/s".

### B. p14_1500's 9 failures in the team evaluator's 114-run sweep

| Run | What happened | Root cause |
|---|---|---|
| `blocks_10cm_s0` | fell at 12 m: one front wheel hit a block face at ~4 m/s, **8,564 N**; yaw 2.5 rad/s, pitch 34° | training `obstacles` is a 20 cm-cell heightfield (≈ 27° ramps, never a vertical face); front wheels tucked to x = +0.02 m |
| `mixed_s0` | trunk contact on a step deck after a blocks section | same |
| `stack_uneven` ×3, `stack_bars` ×3 | roll / pitch over; first the calf touches its own hip (calf −2.83…−2.90 rad, limit −2.8) | Phase 14's stacked event reached only about **half** the sweep's whole-robot CoM shift |
| `m25_corner` | rolled over at 99.4 m (25 kg, corner CoM) | trained payload stopped at +10 kg |

No leg ever touched another leg in any run. The only self-contact was calf ↔ own hip, in the stacked runs.

## What changes (vs Phase 14)

### A. Deployable posture (review meeting)

| # | Change | Term / knob |
|---|---|---|
| A1 | **Level body:** \|pitch\| + \|roll\| beyond 2° costs 5 per rad. **Ride height held at the stance height (0.44 m) at every speed**; Phase 14 dropped it 6 cm at speed. | `body_level` −5 (`XT15_LEVEL_W`, `XT15_LEVEL_DEG`); `ride_height` drop 0 (`XT15_DROP`) |
| A2 | **Hips at 0:** squared hip ab/adduction at every speed, replacing the L1 −0.1 term. CaT 0.03 when any hip passes 0.30 rad (full at 0.45). A hip at 0 is what keeps the track at 0.40 m. | `hip_zero` −4 (`XT15_HIP_W`); `XT15_HIP_FREE`, `XT15_CAT_HIP` |
| A3 | **Wheels under the front of the body:** a grounded front axle may sit at most 5 cm behind its hip, a rear axle 15 cm; the excess costs 10 per m. CaT 0.03 when a front axle is 10–20 cm behind its hip. | `behind_hip` −10 (`XT15_BEHIND_W`, `XT15_FRONT_BACK`, `XT15_REAR_BACK`); `XT15_CAT_FRONT` |
| A4 | **Safe gap between legs at every speed:** FL–FR and RL–RR axle distance ≥ 0.32 m (surface gap ≈ 0.27 m; standing 0.396 / 0.34 m); shortfall 10 per m. CaT 0.03 below 0.28 m (full at 0.22 m). Phase 14's width and front-rear-gap terms now apply from 0.05 m/s. | `lateral_gap` −10 (`XT15_GAP_W`, `XT15_GAP_MIN`); `XT15_GAP_CAT`, `XT15_CAT_GAP` |
| A5 | **Smooth joints at speed:** `action_rate` and `smoothness` relaxed by 40 % above 3.6 m/s (was 80 %), in both the term and the penalty-stage schedule. | `XT15_RELAX` |
| A6 | **Legs only past the wheel limit:** the stroke, swing-protraction and air-time rewards start at 3.8 m/s (was 3.0). Up to ~3.8 m/s the robot rolls in its stance pose. | `LEG_DRIVE_V0` |

The CaT parts (A2–A4) ramp in over 300 iterations on top of Phase 13's tilt / tumbling CaT; the cap is 0.06 (was
0.05). The calibrated stance pays nothing in any of these terms. p14_1500's measured running stance pays:
- wheels behind hips 0.36 m;
- lateral gap 0.17 m short;
- hips 0.23 rad²;
- CaT 0.022.

### B. Sweep failures

| # | Change | Term / knob | Aimed at |
|---|---|---|---|
| B7 | **Box-built `blocks` tile** at 8 %: 0.3–0.6 m boxes, 50–100 % of a 5 → 12 cm maximum by difficulty, vertical faces, scattered so usually one wheel hits; spawn platform clear; ~310 boxes per 24 m tile. Shares: flat 0.45, rough 0.12, blocks 0.08, curbs 0.07, ridges 0.06, rubble 0.06, obstacles 0.05, steps 0.04, washboard 0.04, waves 0.03. Blocks start at a 3.0 m/s limit. | `BoxBlocksTerrainCfg`, `XT15_BLOCK_DENSITY` | blocks, mixed |
| B7 | **Wheel impact penalty:** each wheel's contact force above 700 N (≈ 3 × body weight; running peaks 300–600 N) pays (F − 700) / 700, capped at 10 per wheel. Also answers the review's "large contact forces when not needed". | `wheel_impact` −1, `XT15_IMPACT_W`, `XT15_IMPACT_F0` | blocks, mixed |
| B8 | **The sweep's payload, exactly:** on 25 % of resets a box of 6–12 kg (70 %) or 12–25 kg (30 %) at p = robot CoM + shift × (M + kg) / kg, merged into the trunk with exact parallel-axis inertia. Shift: 60 % a corner (±5–7 cm in x and y, +10–14 cm up), else one axis. Replaces Phase 14's stacked event. | `sweep_payload15`, `XT15_PAYLOAD`, `XT15_HEAVY` | stacked ×6, m25_corner |
| B9 | **Knee fold penalty:** each calf past −2.55 rad (limit −2.8) pays the excess in rad. | `knee_fold` −10, `XT15_KNEE_W`, `XT15_KNEE_MIN` | stacked ×6 |
| — | Limits carried by terrain name from p14_1500 (flat 7.0, …, curbs 1.0); blocks start at 3.0. 2000 iterations. | `Phase15Runner._carry_limits` | — |

Unchanged from Phase 14:
- the curbs;
- entropy 0.0003 and noise caps 0.35 / 0.25;
- the evaluator wheels, the loose speed exam and the gait clock;
- pushes at every speed;
- 20 s episodes and 4096 envs.

## Expected trade-off

The flat-dash speed will probably drop below p14_1500's 5.75 m/s. Above 3.87 m/s the speed came from a long stroke
with the front wheels 16 cm behind the hips; that is now limited to 5 cm. The review puts the deployability gate
first, so this is deliberate. Once a checkpoint passes the gate, speed and COT can be pushed in the next phase.

## Not in this phase

- The review's other points:
  - VY and yaw tracking: the sweep's B group passes 11/11, so nothing new was added;
  - a softer response at command onset;
  - motor derating: there is torque reserve −1.5, but no derated actuator model yet;
  - the leg dyno curve, with the wheel curve to follow.
- A policy-modulated gait clock.
- RMA teacher → student.

## Run (DOD, 4096 envs)

```bash
bash scripts/train_phase15.sh
```

The launcher first runs `test_phase15.py` (~2 min), then trains 2000 iterations from `runs/p14_1500/model_1500.pt`.
To resume: `RESUME=/abs/.../model_N.pt bash scripts/train_phase15.sh`.

**Speed.** The blocks add ~3,100 static box geoms, and a CPU step was 40 % slower than Phase 14. If the GPU run is
much slower than Phase 14's 2.4 h per 2500 iterations, restart with `XT15_BLOCK_DENSITY=0.08`.

## What to watch (TensorBoard)

| Tag | Healthy |
|---|---|
| `Episode_Reward/hip_zero`, `behind_hip`, `lateral_gap`, `body_level` | shrinking toward 0 within ~500 iterations |
| `cat/delta_mean`, `cat/violation_frac` | rise during the 300-iteration ramp, then fall |
| `Episode_Termination/self_collision` | below Phase 14's 0.11–0.13 |
| `Curriculum/speed_levels/cap/blocks`, `p_fall_run/blocks` | cap rising from 3.0; falls below 0.10 |
| `Episode_Reward/wheel_impact`, `knee_fold` | shrinking / near 0 |
| `Curriculum/speed_levels/measured/flat_dash` | expect a dip; worry below ~4.5 m/s |
| `Train/mean_episode_length` | not collapsing (a sign the constraints are too hard) |

## Choosing a checkpoint

Run the scenario sweep (`scripts/eval_scenario_dhav1w.sh <model_N_jit.pt>`, 114 runs) on several checkpoints, then measure
the posture (pitch, front wheel vs hip, hip angle, wheel gaps) by speed band, as in the table above. A checkpoint
counts as deployable when:
- body within ~2° of level;
- hips ≲ 0.15 rad;
- front wheels within 5 cm of their hips;
- wheel gaps ≳ 0.25 m;
- no self-collision and no in-spec falls.

Among the deployable checkpoints, choose by speed and COT.

## Knobs (`XT15_*`, see `phase15_tasks.py`)

| Symptom | Change |
|---|---|
| Robot stops or crawls (constraints too hard) | `XT15_CAT_HIP=0.015 XT15_CAT_FRONT=0.015 XT15_CAT_GAP=0.015`, or `XT15_BEHIND_W=-5` |
| Posture terms not shrinking by ~800 | `XT15_CAT_*=0.05` |
| Still nose-down | `XT15_LEVEL_W=-10` |
| Stroke too short for any speed above 4 m/s | `XT15_FRONT_BACK=0.08` |
| Blocks never pass | `XT15_IMPACT_W=-2`; check `cap/blocks` |
| Flat speed falls with the payload | `XT15_PAYLOAD=0.15 XT15_HEAVY=0.2` |
| GPU too slow | `XT15_BLOCK_DENSITY=0.08` |

## Verified locally (CPU, mjlab 1.5.3 / rsl_rl 5.4.0, MuJoCo 3.10)

`scripts/test_phase15.py`: PASS (43 checks). It checks:
- the config:
  - review terms present, the old hip term removed, ride-height drop 0;
  - stance terms from 0.05 m/s; smoothing relax 0.4 in both the term and the stage schedule; leg drive from 3.8 m/s;
  - the 10 terrain types; the stance CaT (hip, front, gap) on top of the tilt CaT; the payload event replacing the
    stacked one; PPO settings;
- the blocks tile: ~310 blocks, heights by difficulty, 0.3–0.6 m sides, platform clear, built from boxes;
- the payload, against the sweep's own two-body model: the whole-robot CoM moves by exactly the sweep's shift
  (10 kg and 25 kg corner, 15 kg −x), and the inertia matches to 1e-15;
- the terms:
  - the calibrated stance pays nothing;
  - p14_1500's measured running stance pays the expected amounts in every term and hits the CaT (0.022);
  - a swinging front wheel doesn't count;
  - body level: 1.5° is free, 5° pays 3°;
  - knee fold, and wheel impact (capped at 10);
  - the CaT is off before its ramp;
- the live env: 67 rewards finite, CaT ≤ 0.06, payloads 6–25 kg, obs 1440 / 16 actions;
- the warm start: p14_1500 loads with no missing keys, limits carried by name (blocks 3.0); TorchScript == model
  (5e-6).

Smoke runs:
- 3-iteration warm-started runs (64 envs) saved checkpoints;
- `--resume_from` restored the 10 limits.

**Not verified:** anything that needs the GPU run, including whether the posture actually changes, the speed cost,
the blocks pass rate, and GPU step time.
