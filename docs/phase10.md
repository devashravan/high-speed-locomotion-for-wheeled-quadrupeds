# Phase 10: Phase 8 `model_4400` + mirror-symmetric actor, leg-propulsion rewards, strict fall exam

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase10` · launcher `scripts/train_phase10.sh` ·
checks `scripts/test_phase10.py` · logs `logs/him_rsl_rl/mjlab/dhav1w/phase10/`

Continues Phase 8 (`docs/phase8.md`) from `model_4400`: same framework, same deploy contract
(blind 60 × 24 input, 16 actions, one TorchScript file). The speed grid and terrain levels of the
checkpoint are carried over.

## Why

100 m full-stick runs in MuJoCo (`scripts/sprint_eval_dhav1w.py`, 70 runs):

| Policy | Flat avg / top at 6 m/s stick | Heading change on flat | Terrain runs failed (of 66) |
|---|---|---|---|
| member A's soup | 5.48 / 5.92 | 1° | 19 |
| Phase 8 `model_4400` | 4.48 / 4.88 | 42–78° | 6 |
| Phase 8 `model_4400` + mirror, no training | 4.49 / 4.78 | 0–1° | 8 (5 are stalls on stairs) |

Phase 8 is the stable one; it lacks the soup's straight line and its speed above 4.5 m/s.

## Changes

### 1. Mirror-symmetric actor (`rl/phase10_model.py`), from member A's Phase 3

Mean action `μ(s) = ½ [ f(s) + M_a f(M_s s) ]`, `f` = the whole Phase 8 actor. `M_s`, `M_a` are the
left/right mirror of observation and action, taken from the env's own mirror (`rl/symmetry.py`), so
`μ(M_s s) = M_a μ(s)` for any weights. The trot clock mirrors as `[sin, cos] → [−sin, −cos]`.
The velocity estimator is trained on both branches. The exported TorchScript carries the mirror
(two passes per call). `model_4400` loads unchanged.

### 2. Leg-propulsion rewards (`mdp/phase10.py`), from member A's Sprint / Robust tasks

All gated on the target speed of the tile under the robot (0 at 3.0 m/s, full at 3.5): off where a
tile's limit is low, on where it allows running.

| Term | Weight | Pays |
|---|---|---|
| `stance_retraction` | +1.0 | body faster than the axles of grounded wheels (stance leg sweeping back) |
| `wheel_brake` | −3e-3 | contact force × forward skid of grounded wheels (rim slower than axle) |
| `wheel_air_time` | +1.0 | wheel air time between 0.05 and 0.25 s |
| `wheel_overspeed` | −0.005 | wheel joints above 44 rad/s |

Phase 8's trot clock, reference gait and speed-relaxed penalties stay, at their relaxed weights
from iteration 0 (`gait_imitation` 0.75, `gait_clock_contact` 0.5, `energy_eff` 1.5, `cot_excess`
−0.4). `action_rate` and `smoothness` fade 0.8 at speed (was 0.6). CaT starts at full strength.

### 3. Strict exam

| | Phase 8 | Phase 10 |
|---|---|---|
| raise a cell if falls below | 5 % | 1 % (`XT10_FALL_UP`) |
| lower it if falls above | 12 % | 2.5 % (`XT10_FALL_DOWN`) |
| lower at once above | 25 % | 8 % (`XT10_FALL_HARD`) |
| episodes per exam | 40 | 120 |
| raise: shortfall below | 30 %, 0.80 m/s + 0.15 per m/s above 3.4 | 20 %, 0.55 + 0.10 |
| lower: shortfall above | 45 %, raise bar + 0.60 | 35 %, raise bar + 0.45 |

A fall is charged to the tile it happened on (Phase 8 charged the spawn tile).

At `model_4400` the fall share per cell was 2.5–27 % (flat easy 12.5 %, by spawn tile), so most
cells will be lowered during the first exams until their fall share is under 2.5 %.

### 4. Flat ground

Spawn share 0.14 → 0.22, dash lane 0.15 → 0.25, flat ceiling 7.0 m/s, `flat_sprint` (+1.5):
`clamp(v − 3.0, 0, stick − 3.0)` on flat tiles, scaled down by yaw-rate error.

### 5. Measured speed in TensorBoard

`Curriculum/actual_speed/<terrain>/easy|hard|all`: mean forward speed while the robot is asked for
that tile's limit and past its acceleration ramp. Read it against
`Curriculum/speed_levels/cap/<terrain>/easy|hard`. `Curriculum/actual_speed/flat_dash`: dash-lane
robots on flat after their first 3 s. `.../fastest_terrain`: the highest per-terrain mean.
Updated every 10 iterations.

## Run

```bash
source /home/mars/venvs/dhav/bin/activate
tmux new -s p10
bash scripts/train_phase10.sh
```

Default warm start: `model_4400.pt` of the newest Phase 8 run. 4000 iterations.

## What to watch

| Tag | Healthy |
|---|---|
| `Curriculum/actual_speed/flat/easy`, `flat_dash` | starts near 4.4, rises |
| `Curriculum/speed_levels/cap/flat/easy` | within ~0.7 m/s of the measured speed |
| `Curriculum/speed_levels/atcap_fall_frac/worst_cell` | falls toward 0.025 |
| `Episode_Reward/stance_retraction` | rises; `wheel_brake` moves toward 0 |
| `Episode_Reward/straight_line_hold` | stays at or above its Phase 8 value |
| `Curriculum/speed_levels/cap/*/hard` | may drop early; should not all sit on 0.8 |

If the caps collapse and the measured flat speed drops below 4 m/s (what happened in Phase 9), stop
and restart with `XT10_FALL_DOWN=0.04 XT10_FALL_UP=0.02`.

## Verified locally (CPU)

`scripts/test_phase10.py --ckpt model_4400.pt` PASS: exam bars; actor without maps equals the Phase 8
actor; with maps the mirror error is 0; exported TorchScript equals the model (max |Δa| 2e-6); new
rewards finite; fall charged to the tile under the robot; speed log.
3 training iterations from `model_4400` at 104 envs → export → MuJoCo: flat 4.65 m/s, 1° heading change.

Not verified: whether speed above 4.5 m/s appears, and how far the strict exam lowers the caps.
Both are known only from the GPU run.
