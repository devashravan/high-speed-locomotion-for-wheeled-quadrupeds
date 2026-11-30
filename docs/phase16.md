# Phase 16: speed above 6 m/s with the deployability gate kept, from p15_1000

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase16`, warm start **p15_1000** (the confirmed
Phase 15 checkpoint), 4096 envs, **6000 iterations** (Phase 15: 2000). Same deploy contract as
Phases 8–15: `deploy.yaml` is byte-identical to p15's.

## Why

### Speed: where p15_1000 loses it (100 m flat dash, 9.5 m/s stick, from 8 s)

| | p13_3500 | p14_1500 | p15_1000 |
|---|---|---|---|
| Speed (m/s) | 5.85 | 5.81 | **5.28** |
| Wheel speed | 38 rad/s, at the clip | same | same |
| Speed from rolling alone | 3.3 m/s | 3.3 | 3.3 |
| Legs near their limit | 76 % | 70 % | **40 %** |
| Stride rate | 4.3 Hz | 4.4 | 4.1 |

- The wheels are clipped at 45 rad/s (0.086 m radius); near the clip the DC motor has about 2 Nm of
  its 14 Nm left. Rolling gives 3.3 m/s; **everything above that is the leg sweeping a grounded
  wheel back under the body**. For 6 m/s the sweep must add about 2.7 m/s (p15_1000: about 2.0).
- The legs have the headroom: about 7 rad/s of thigh speed in stance (limit 19 rad/s, about 25 Nm
  still available there).
- Phase 15 held the legs back: leg-drive rewards started at 3.8 m/s (was 3.0); front wheels capped at
  5 cm behind the hip at every instant, which cuts off the back half of each push; leg exploration
  shrank all run (std 0.21 → 0.15, entropy −1.0 → −5.3), and speed sagged after iteration 1400.

### Stacked payload: factor by factor (p15_1000, 10 cm bars, full stick)

| Run | Result |
|---|---|
| Sweep's stack_bars (10 kg corner + 3 pushes + friction 0.3–1.0 + 20 ms + noise) | falls at 4.6 m |
| Payload only | **falls at 8.3 m** |
| Everything except the payload | falls at 14.3 m |
| Latency + noise only | passes, 5.40 m/s |
| Random friction only | passes |

The 10 kg corner payload on bars is enough on its own. Phase 15 drew the payload on 25 % of resets
and bars on 6 % of tiles, so robots almost never trained on both at once.

## What changes (vs Phase 15)

### A. Speed

| # | Change | Phase 15 | Phase 16 |
|---|---|---|---|
| 1 | Leg drive (stroke, protraction, air time) starts at | 3.8 m/s | **3.3 m/s**; stroke weight 2.0 → 2.5 |
| 2 | Front wheel, instant rule (`behind_hip`, CaT) | ≤ 5 cm behind hip, every speed | 5 cm up to 4.5 m/s, **12 cm from 5.5 m/s** |
| 2 | Front wheel, stride average (`front_avg`, new) | – | EMA over grounded steps (0.4 s) **≤ 5 cm behind hip**, −10 |
| 3 | Reach at touchdown (`touchdown_reach`, new) | – | average landing point ahead of the hip (to 15 cm), paid per step, +3, from 3.3 m/s |
| 4 | Terrain mix | full mix all run | **sprint mix** (flat 70 %) to it 1500, blended to the full mix by 2000 |
| 5 | Exploration | entropy 0.0003, no floor | entropy 0.0005, **leg std floor 0.20** |
| – | Iterations | 2000 | **6000** |

Rule 2 keeps XTerra's "wheels under the front of the body" as an average: a wheel may finish its
push behind the hip only if it landed ahead of it.

### B. Deployability

| # | Change | Phase 15 | Phase 16 |
|---|---|---|---|
| 6 | Body level (`body_level`) deadband | 2° | **1° below 1.5 m/s**, 2° from 2.5 m/s |
| 7 | Payload draw | 25 % of resets anywhere | 25 % on easy tiles, **50 % on rough tiles** (ridges, obstacles, blocks, rubble, curbs, steps) |

Kept from Phase 15: hips at 0, leg gap, knee fold, wheel impact, stance CaT, smoothness, leg
actuator strength randomized 0.8–1.1 (covers derated motors).

### C. Team decision (2026-11-24)

| Item | Phase 15 | Phase 16 |
|---|---|---|
| Tallest feature on any tile | 12 cm (curbs, blocks) | **10 cm** (every tile clipped) |
| Payload | 6–25 kg | **6–20 kg** |
| Scoring the scenario sweep | 114 runs | **107 runs**: the seven 25 kg runs (C `m25_*`) are left out of the comparison |

## Expected

About 6.0–6.5 m/s on the flat dash with the posture gate still passing. More than about 7 m/s
would likely need a bounding gait, with more posture and collision risk; not aimed for here.

## Run (DOD, 4096 envs, about 7 h)

```bash
cd ~/inter_iit_mp1/high-speed-locomotion-for-wheeled-quadrupeds && source ../dhav1/bin/activate
tmux new -s p16 "NUM_ENVS=4096 bash scripts/train_phase16.sh 2>&1 | tee p16.log"
```

The launcher finds p15_1000 itself (`runs/p15_1000/model_1000.pt`, else the newest Phase 15 log
folder's `model_1000.pt`); `WARM=...` overrides it. It runs `test_phase16.py` first.

## What to watch (TensorBoard)

- `Curriculum/speed_levels/measured/flat_dash` and `.../flat`: should pass 5.5 during the sprint
  stage (to it 1500) and hold above it after the blend.
- `Episode_Reward/stance_stroke`, `touchdown_reach` rising; `front_avg`, `behind_hip` staying small.
- `Episode_Reward/hip_zero`, `lateral_gap`, `body_level`: no worse than Phase 15's end.
- `Loss/cat/violation_frac` below about 10 %.
- `Policy/std/dim_*` legs at or above 0.20 (the floor).
- `Curriculum/terrain_sampler/sprint_to_full`: 0 to it 1500, 1 from 2000.
- After 2000: `p_fall_run` on blocks / ridges / curbs, now with more payloads on them.

## Choosing a checkpoint

1. the scenario sweep (107 runs without `m25_*`) and the posture-by-speed check: pitch at 0–1.5 m/s,
   hip angle, front wheel average vs hip, closest wheel gaps. Posture first.
2. Then flat speed and the score test. Compare against p15_1000 (sweep 101/107, flat 5.26 m/s).

## Knobs (`XT16_*`, see `phase16_tasks.py`)

| Knob | Default | What |
|---|---|---|
| `XT16_ITERS` | 6000 | iterations |
| `XT16_ENTROPY` | 0.0005 | entropy bonus |
| `XT16_STD_LEG_MIN` | 0.20 | leg action std floor |
| `XT16_LEG_V0` | 3.3 | leg drive start (m/s) |
| `XT16_STROKE_W` | 2.5 | stance stroke weight |
| `XT16_FRONT_BACK` / `_FAST` | 0.05 / 0.12 | front wheel allowance behind hip, slow / fast (m) |
| `XT16_FAST_V0` / `_V1` | 4.5 / 5.5 | speed band where the allowance grows (m/s) |
| `XT16_AVG_W` / `_BACK` / `_TAU` | −10 / 0.05 / 0.4 | stride-average rule: weight, allowance (m), time constant (s) |
| `XT16_REACH_W` / `_MAX` | 3 / 0.15 | touchdown reach weight, cap (m) |
| `XT16_LEVEL_SLOW_DEG` | 1 | body-level deadband at low speed |
| `XT16_PAYLOAD` / `_ROUGH` | 0.25 / 0.5 | payload chance on easy / rough tiles |
| `XT16_MAX_HEIGHT` | 0.10 | tallest feature on any tile (m) |
| `XT16_SPRINT_IT` / `_BLEND_IT` | 1500 / 2000 | sprint mix until, full mix from |

## Verified locally (CPU, mjlab 1.5.3 / rsl_rl 5.4.0, MuJoCo 3.10)

- `scripts/test_phase16.py`: 31 checks; 30 pass on the Mac. With the stand-in p14_1500 checkpoint (the Mac has no
  full p15_1000 checkpoint) the "10-tile speed grid" check fails as expected; it passes on the DOD.
- 3-iteration warm-start training and a 2-iteration resume on CPU; new terms and the sprint mix
  (flat 0.70) are logged; `deploy.yaml` identical to p15's.
