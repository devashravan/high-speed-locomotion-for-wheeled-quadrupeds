# Phase 16e: p16d_1600 aimed at its sweep failures

Warm start: **p16d_1600**, our best model. It passes 97/107 on the scenario sweep, 94/98 without stacked, and 50/60 on the speed ladder. It has 4 non-stacked failures:

| Run | Result | Measured |
|---|---|---|
| blocks 10 cm, seed 0 | left the track (2.6 m off) | trunk hit a block at 2.2 s, body dropped to 0.29 m, heading swung 39° |
| blocks 10 cm, seed 1 | fell at 76 m | trunk hit at 4.8 s, body dropped to 0.18 m, pitched 30° |
| mixed course, seed 2 | fell at 17.5 m, 4.2 m/s | trunk hit at 5.2 s, body dropped to 0.15 m, pitched 24° |
| latency 30 ms, seed 0 | self-collision | leg joints at 1.43× rated speed, legs at their torque limit 58 % of the time |

Causes:
1. **Blocks were never trained at speed.** The blocks tile's speed limit sat at its 0.8 m/s floor for all of Phase 16c and 16d: the speed exam saw falls in 22–37 % of runs, half of them with a payload. The sweep runs blocks at about 4 m/s.
2. **The swing lift is lower than the blocks.** The reference lifts the foot 5–6 cm at speed, under the 10 cm blocks. The trunk hit a block in all three blocks runs, including the one that passed.
3. **Legs run past their rated speed:** 1.28–1.44× rated on rough ground (1.02× on flat), and 1.43× in the 30 ms latency self-collision.

## What changes

| # | Change | Where |
|---|---|---|
| A1 | Blocks tile speed limit floored at **3 m/s**. It is applied before and after every exam, so the warm start's 0.8 m/s is lifted at once. | `speed_cells16e` |
| A2 | Blocks spawn share 0.08 → **0.14** (flat 0.45 → 0.39); full terrain mix from iteration 0 | terrain sampler |
| A3 | Payload chance on blocks 50 % → **15 %** | `sweep_payload` |
| B | Swing lift **11 cm** on tiles with 10 cm features (blocks, steps, curbs, obstacles, ridges, rubble), ramped in from 1 to 2 m/s, in both the gait and knee references; 6 cm elsewhere | `gait_imitation16e`, `knee_imitation16e` |
| C | Leg joint-speed reserve: cost from 0.8 of rated speed (was 0.85), weight −3 (was −1) | `leg_speed_reserve` |
| — | Unchanged: everything from Phase 16d. Actuator delay in training is already 5–35 ms. | |

1000 iterations, saved every 100. Phase 16d's best checkpoint came early and later ones got worse on rough ground, so the run is kept short.

## Checks (Mac, CPU)

**`test_phase16e.py` passes:**
- the config;
- the 11 cm lift raises the mid-swing foot 5 cm with stance unchanged;
- the blocks floor lifts 0.8 m/s to 3.0 and leaves other tiles untouched.

**8-iteration smoke run:** clean. `cap/blocks` is 3.0 and `share/blocks` 0.14 from the first iteration. `deploy.yaml` gives `lin_vel_x` [−1, 7].

**Launcher end-to-end test:** passed.

## Run (DOD)

```bash
bash scripts/train_phase16e.sh          # finds logs/**/phase16d/**/model_1600.pt; 4096 envs, 1000 iterations
```

## What to watch

| Log key | Expected |
|---|---|
| `speed_levels/cap/blocks` | 3.0 or more, never below |
| `speed_levels/p_fall_run/blocks` | falling (Phase 16d: 0.22–0.37) |
| `speed_levels/measured/blocks` | rising toward 3 or more (Phase 16d: 1.4–1.7) |
| `Episode_Termination/base_contact` | falling |
| `leg_speed_reserve` | toward 0 |

## Choosing a checkpoint

Evaluate every 100th checkpoint on DOD: the full sweep plus the ladder, with the same command as for Phase 16d. Then compare blocks and the mixed course, latency 30 ms, leg joint speed on rough ground, and the total against p16d_1600.

## Knobs

| Variable | Default |
|---|---|
| `XT16E_BLOCKS_FLOOR` | 3.0 m/s |
| `XT16E_BLOCKS_SHARE` | 0.14 |
| `XT16E_BLOCKS_PAYLOAD` | 0.15 |
| `XT16E_LIFT_ROUGH` | 0.11 m |
| `XT16E_LEG_SPEED_W` | −3 |
| `XT16E_LEG_SPEED_U0` | 0.8 |
| `XT16E_ITERS` | 1000 |
| `XT16E_SAVE_EVERY` | 100 |

`XT16D_*` and older knobs still apply underneath.
