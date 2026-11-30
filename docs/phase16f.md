# Phase 16f: wheel cap to 39.5, adaptive speed on rough ground, launch posture

Warm start: **p16e_700** (93/98 sweep without stacked on DOD, ladder 41/44). Its failures:

| Failure | Measured |
|---|---|
| 10 cm step, 3 seeds (DOD only; passes on the Mac) | a bad step-up at 88 m drops the body to 0.26 m; it stays crouched (thighs ~1.5 rad, 0.29–0.31 m) for 1.5 s, yaws the wrong way, and the next step-up lands the trunk on the edge (0.15 m, pitch 18°) |
| 10 cm blocks, seeds 1 and 2 | leaves the track at 4.4–4.5 m/s. The evaluator commands 7 m/s there; in training the blocks command was only ever the tile's own limit |
| Ladder pay20 at 5, 6, 7 m/s | trunk contact 0.37–0.52 s after the command steps from 0. The same launch squat shows without payload: rear calves fold to −2.15 rad, front thighs swing to 0, body 0.44 → 0.31 m in 0.4 s |

## What changes

| # | Change | Where |
|---|---|---|
| 1 | **Wheel cap 38 → 39.5 rad/s** in the policy (exported with it). Speed cost from 38 (was 36); CaT from 39, maximum at 40 (was 38.5 → 41.5); steep penalty on the measured wheel speed from 39.5 (weight −10: 1 per wheel at 40, 4 at 40.5). | `phase16f_rl_cfg.py`, `wheel_limit16f` |
| 2 | **Adaptive speed on rough tiles.** Limits: blocks and steps 3 m/s, curbs/obstacles/ridges/rubble 3.5. On those tiles 60 % of forward segments show the actor a fast command (4–7.5 m/s, like the evaluator's "max") while the rewards track the tile limit, so the robot learns to slow down by feel and step over with its legs. | `Phase16fVelocityCommand._rough_lane`, `speed_cells16f` |
| 3 | **Launch lane:** 25 % of episodes stand still for 0.5–1.5 s and then step to 3–7.5 m/s observed (target: the tile limit), as every evaluator run starts. | `Phase16fVelocityCommand._launch_lane` |
| 4 | **Ride-height floor:** body below 0.37 m costs ((0.37 − h)/0.05)², weight −4, ×3 for 1.5 s after a launch. Targets the launch squat and the step crouch. | `height_floor16f` |
| 5 | **Heavier payload on flat:** chance 0.35 (was 0.25), heavy band (12–20 kg) 45 % (was 30 %). For the pay20 ladder. | `sweep_payload` |
| — | **Unchanged:** everything from 16b–16e (walk cap, backward, posture, knees, yaw hold, 11 cm rough lift, leg speed reserve). | |

## Checks (Mac, CPU)

- `test_phase16f.py` passes: config (82 terms, cap 39.5 ≤ 40, ceilings), wheel limit (0 at 39.5, 1 per wheel at 40), bounds (steps 4.5 → 3.0, blocks floored at 3), height floor (0 at 0.44 m, ×3 after a launch).
- 8-iteration smoke run: clean. `cap/blocks` 3.0, `cap/steps` 3.0, `cap/rubble` 3.5, `rough_frac` active, `height_floor` and `wheel_limit` finite.
- Live env check: launch envs hold at 0 then step to e.g. 7.26 m/s observed with target 3.5; rough envs see ~7.3 m/s and track 3.0–3.5.
- Launcher end-to-end: passed.

## Run (DOD)

```bash
bash scripts/train_phase16f.sh          # finds logs/**/phase16e/**/model_700.pt; 4096 envs, 800 iterations
```

## What to watch

| Log key | Expected |
|---|---|
| `wheel_limit` | toward 0 |
| `height_floor` | toward 0 |
| `twist/rough_frac`, `twist/launch_frac` | lanes in use |
| `speed_levels/cap/blocks`, `cap/steps` | 3.0 |
| `Episode_Termination/base_contact` | falling |
| `measured/flat_dash` | not below 16e's |

## Knobs

| Area | Variables (defaults) |
|---|---|
| Wheels | `XT16F_WHEEL_CAP` (39.5, never above 40), `XT16F_WHEEL_SOFT` (38), `XT16F_WHEEL_HARD` (39), `XT16F_WHEEL_LIMIT_W` (−10) |
| Rough speed | `XT16F_ROUGH` (0.6), `XT16F_ROUGH_OBS` (4.0), `XT16F_STEP_VX` (3.0), `XT16F_ROUGH_VX` (3.5) |
| Launch | `XT16F_LAUNCH` (0.25) |
| Height floor | `XT16F_FLOOR` (0.37), `XT16F_FLOOR_W` (−4) |
| Payload | `XT16F_FLAT_PAYLOAD` (0.35), `XT16F_HEAVY` (0.45) |
| Training run | `XT16F_ITERS` (800), `XT16F_SAVE_EVERY` (100) |

`XT16E_*` and older knobs still apply underneath.
