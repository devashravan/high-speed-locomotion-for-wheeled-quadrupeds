# Phase 14: stance, ride height and leg drive for speed, from p13_3500

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase14` · launcher `scripts/train_phase14.sh` ·
checks `scripts/test_phase14.py` · logs `logs/him_rsl_rl/mjlab/dhav1w/phase14/`

Phase 14 is warm-started from `runs/p13_3500/model_3500.pt` and built on the Phase 13 env. The deploy contract is
unchanged:
- a blind 60 × 24 input and 16 actions;
- one TorchScript file that runs its own gait clock and the left/right mirror.

## Why: what p13_3500 does at speed

Measured in MuJoCo on the scenario sweep's 100 m dash over 8 cm uneven ground (4.66 m/s held):

| Finding | Number | Consequence |
|---|---|---|
| Wheels can't push past ~3.9 m/s | radius 0.086 m × 45 rad/s clip; wheel torque saturated 99.9 % of the run | every m/s above 3.9 comes from the leg sweeping back |
| Stance narrows while running | axles 0.198 m off the centre line standing, 0.157 m running (track 0.40 → 0.31 m) | less roll margin; legs close enough to touch (6 self-collision runs in the sweep) |
| Front wheels tucked back | front thighs ~1.08 rad (0.65 standing); front axles at x = +0.08 m (+0.23 standing) | support edge just ahead of the CoM: the trunk pitches into a 10 cm step (3 / 3 falls) |
| Legs near their limits | leg torque saturated 73 % | more speed needs a longer stroke, not only a faster one |
| Phase 13 noise grew | wheels back at the 0.4 cap, entropy 4.4 → 8.8 | jitter; no sharpening at the top speed |
| The speed exam is not the limit | shortfall sat at the 15 % bar from iteration ~2500 | the limits stopped where the robot stopped; raise the robot, not the limits |

## What changes (vs Phase 13)

| # | Change | Term / knob |
|---|---|---|
| 1 | **Open stance while moving** (≥ 0.3 m/s commanded): each axle ≥ 0.18 m off the centre line; the most-forward *grounded* axle ≥ 0.12 m ahead of the base (swing legs don't count, so the stroke still sweeps back); front-to-rear axle gap ≥ 0.35 m per side; self-collision −10 (was −5). The calibrated stance pays nothing. | `stance_width` −5 / m, `front_support` −10 / m, `leg_clearance` −10 / m |
| 2 | **Ride height by speed:** 0.44 m up to 3 m/s, linear to 0.38 m at 6 m/s and above. Lower CoM, longer stroke. Standing height unchanged (README: calibrated stance at zero command). Replaces `base_height`. | `ride_height` −20, `XT14_DROP` 0.06 |
| 3 | **Leg drive:** stance stroke weight 2.0 (was 1.5). | `XT14_STROKE_W` |
| 4 | **Commands around the robot's own speed:** half of the mid-episode forward segments (was a quarter). Phase 13's exam kept. | `XT14_NEAR` 0.5 |
| 5 | **Cost of transport:** COT, energy, wheel-brake and torque penalties at their final strength from iteration 0 (a warm start re-ran Phase 13's half-strength first stage); leg torque reserve −1.5 (was −1). | `penalty_stages` hold 0 |
| 6 | **Robustness:** new full-width `curbs` tile at 8 %: box decks 4–12 cm tall with vertical edges, 0.8–2 m long and 0.8–2 m apart, about 3 per tile (the sweep's `step`). Built from boxes rather than a heightfield: the first version used a 5 cm heightfield, which overflowed MuJoCo-Warp's 50-contact limit per heightfield pair on the GPU and dropped contacts; flat 0.55 → 0.48, steps 0.07 → 0.05, washboard 0.04 → 0.05. 15 % of resets carry the stacked payload: trunk 8.1 → 14.7–19.1 kg (6.6–11 kg on top), CoM 5–7 cm into a random corner and 10–14 cm up, on top of the pushes, friction and actuator randomization. | `HfCurbTerrainCfg`, `stacked_payload` |
| 7 | **Small action noise:** entropy 0.0003 (was 0.002); caps legs 0.35, wheels 0.25; every raw std moved inside its cap at the start (legs ≤ 0.315, wheels ≤ 0.225). | `XT14_ENTROPY`, `XT14_STD_*` |
| 8 | **Speed limits carried by terrain name** from p13_3500 (flat 7.0, rough 5.75, …); curbs start at 4.0. 2500 iterations. | `Phase14Runner._carry_limits` |

Unchanged from Phase 13:
- evaluator wheels and rolling resistance;
- the loose speed exam (10 % / 20 % / 35 %);
- the threshold penalties;
- CaT ≤ 0.05;
- the gait clock, to 5.2 Hz;
- 20 s episodes and 4096 envs.

## Not in this phase (next steps)

- **Policy-modulated gait clock.** The clock frequency would need a 17th action. That changes the action width,
  so the warm start and the evaluator contract need a separate design. The current clock is
  `clip(1.6 + 0.4·|vx|, 2, 5.2)` Hz, which gives 4.4 Hz at 7 m/s, so the cap isn't what holds speed down.
- **RMA teacher → student.** The actor already regresses hidden factors from its 24-frame history (the
  `extrinsics` loss). The missing half is:
  - a teacher that also gets a height scan under the wheels, plus friction and payload;
  - DAgger distillation into the blind student;
  - a short-window (~0.2 s) branch so a sudden bump changes the action within a few steps.

  This is a separate stage after this run.

## Run (DOD, 4096 envs)

```bash
bash scripts/train_phase14.sh
```

The launcher first runs `test_phase14.py` (~1 min), then trains 2500 iterations from `runs/p13_3500/model_3500.pt`.
To resume: `RESUME=/abs/.../model_N.pt bash scripts/train_phase14.sh`.

## What to watch (TensorBoard)

| Tag | Healthy |
|---|---|
| `Episode_Reward/stance_width`, `front_support`, `leg_clearance` | shrinking toward 0 within ~500 iterations |
| `Episode_Termination/self_collision` | below Phase 13's 0.13–0.16 and falling |
| `Curriculum/speed_levels/measured/flat_dash` | above 5.6 (p13_3500) and rising |
| `Curriculum/speed_levels/cap/curbs` | rising from 4.0 |
| `Policy/std/dim_*`, `Loss/entropy` | **falling** (Phase 13: rising) |
| `Episode_Reward/ride_height` | small; a large value means the height target is fighting the stroke (try `XT14_DROP=0.04`) |

## Choosing a checkpoint

Use the scenario sweep (`scripts/eval_scenario_dhav1w.sh <model_N_jit.pt>`, 114 runs), as for p13_3500 (102 / 114,
5.80 m/s flat). Keep the fastest checkpoint with no in-spec falls or self-collisions. If none is clean, compare:
- pass count, especially the `step_10cm` and stacked `H` runs;
- flat-dash speed against p13_3500.

## Knobs (`XT14_*`, see `phase14_tasks.py`)

| Symptom | Change |
|---|---|
| Robot slows down (stance terms fight the stroke) | `XT14_WIDTH_W=-2 XT14_FRONT_W=-4` |
| Still self-colliding | `XT14_SELF_W=-20` |
| Height drop costs speed | `XT14_DROP=0.03` |
| Noise collapses too early (no learning) | `XT14_ENTROPY=0.001` |
| Curbs never pass | `XT14_STACKED=0.08` (fewer stacked resets), check `cap/curbs` |

## Verified locally (CPU, mjlab 1.5.3 / rsl_rl 5.4.0)

`scripts/test_phase14.py`: PASS (35 checks). It checks:
- the config;
- the curb tile: deck heights by difficulty, sharp edges, full width, flat spawn platform; built from boxes;
- the geometry terms: zero in the calibrated stance; p13_3500's measured running stance pays 0.10 m of width and
  0.04 m of support edge; a swing leg doesn't count as support;
- ride-height targets of 0.44, 0.41 and 0.38 m;
- all 62 rewards finite in a live env;
- the stacked payload: CoM in all four corners and up, trunk heavier;
- the warm start: p13_3500 loads with no missing keys; limits carried by name; std inside the caps;
- that the TorchScript matches the model (max |Δa| 2.4e-6).

Smoke runs:
- a 3-iteration warm-started run (64 envs) saved checkpoints;
- `--resume_from` restored the 9 limits, rows and learning progress.

With about 92 % of 128 robots on curbs for 400 steps, no robot's height-field overflow flag was set. The CPU build doesn't reproduce the GPU warning, even for a 5 cm heightfield, so the fix rests on the curbs no longer being a heightfield: they can't trigger it. Confirm on the DOD that the warning is gone.

**Not verified:** anything that needs the GPU run, including speed, safety, and whether the stance terms cost
speed.
