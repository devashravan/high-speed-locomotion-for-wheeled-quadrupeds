# p10_400: Phase 10, iteration 400

Phase 10 continues `runs/p8_4400` with the mirror-symmetric actor trained in, Soumil's leg-propulsion
rewards, a strict fall exam and a flat-speed push. Iteration 400 is the best checkpoint of the 4000-iteration
run: **the fastest of our models on 10 of 12 terrains, with the mirror's straight heading, but 3 falls in
70 sprint runs** (p8_4400_mirror has 0).

| File | What it is |
|---|---|
| `model_400.pt` | rsl_rl checkpoint, iteration 400 of run `2026-11-12_20-54-15_p10` (actor includes the mirror maps) |
| `model_400_jit.pt` | TorchScript export; gait clock and mirror are inside the file |
| `params/` | `deploy.yaml`, `agent.yaml`, `env.yaml` of that run (same input layout as Phase 8) |
| `tests/sprint_70.csv` | raw results of the 70-run MuJoCo sprint below |
| `Changes.md` | what Phase 10 changed, and what the run did |

## Training

| | |
|---|---|
| Task | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase10` (`scripts/train_phase10.sh`, design in `docs/phase10.md`) |
| Warm start | `runs/p8_4400/model_4400.pt`, with its speed limits and terrain levels carried over |
| Actor | `MirrorPhaseAdaptiveModel` (`xterra_loco/mjlab/rl/phase10_model.py`) |
| Envs / iterations | 4096 envs on mars; run length 4000 iterations, this is iteration 400 |
| Speed limits at 400 | easy cells average 5.16 m/s (flat 5.55, slopes 6.6, washboard 6.8); hard cells average 2.3 m/s |

### Why iteration 400

Seven checkpoints (400, 1000, 2000, 2200, 3000, 3800, 3999) were run through the same 70-run sprint.
TensorBoard shows the run at its fastest around iterations 300–600: after that the strict 2.5 % fall bar kept lowering the
speed limits (easy average 5.19 → 4.64 m/s, hard cells to the 0.8 m/s floor), while the training fall share stayed at 10–12 %.
Later checkpoints became slower and their heading got worse.

| Checkpoint | Fell | Trunk | Stall | Flat avg / top at 6 m/s | Terrain avg | Heading mean / max |
|---|---|---|---|---|---|---|
| **400** | 3 | 4 | 4 | **4.73 / 5.02** | **3.52** | **13° / 137°** |
| 1000 | 4 | 10 | 3 | 4.60 / 4.82 | 3.47 | 14° / 78° |
| 2000 | 3 | 5 | 2 | 4.46 / 4.70 | 3.20 | 24° / 196° |
| 2200 | 2 | 6 | 4 | 4.57 / 4.87 | 3.12 | 21° / 211° |
| 3000 | 7 | 4 | 1 | 4.43 / 4.68 | 3.19 | 23° / 139° |
| 3800 | 5 | 6 | 1 | 4.37 / 4.62 | 3.27 | 30° / 188° |
| 3999 | 4 | 4 | 2 | 4.70 / 5.01 | 3.34 | 28° / 120° |

## Use

```bash
python scripts/sprint_eval_dhav1w.py -p runs/p10_400/model_400_jit.pt --vmax 6.0
```

```bash
/opt/anaconda3/envs/dhav/bin/mjpython scripts/sprint_eval_dhav1w.py -p runs/p10_400/model_400_jit.pt --vmax 6.0 --viewer --only flat_v6
```

## Results: 70-run MuJoCo sprint (`scripts/sprint_eval_dhav1w.py`, defaults)

100 m sprint from standing at full stick (vx = 6 m/s; flat also 4, 5, 6.5 m/s), 11 terrains ×
difficulty 0.5 / 1.0 × 3 seeds.

**Totals: 3 fell, 4 trunk, 4 stall. Flat 4.73 m/s average / 5.02 top at 6 m/s. Mean heading change 13°, up to 137°.**

| Run set | Runs | ok | fell | trunk | stall | avg m/s | top m/s | mean heading change |
|---|---|---|---|---|---|---|---|---|
| flat | 4 | 4 | 0 | 0 | 0 | 4.54 | 5.02 | 1° |
| random_rough d0.5 | 3 | 3 | 0 | 0 | 0 | 3.84 | 5.02 | 19° |
| random_rough d1 | 3 | 3 | 0 | 0 | 0 | 3.27 | 5.02 | 22° |
| slope d0.5 | 3 | 3 | 0 | 0 | 0 | 3.19 | 4.54 | 3° |
| slope d1 | 3 | 3 | 0 | 0 | 0 | 2.17 | 4.62 | 1° |
| obstacles d0.5 | 3 | 3 | 0 | 0 | 0 | 4.23 | 5.02 | 26° |
| obstacles d1 | 3 | 1 | 1 | 1 | 0 | 3.49 | 5.02 | 47° |
| stairs d0.5 | 3 | 1 | 0 | 0 | 2 | 1.85 | 5.02 | 11° |
| stairs d1 | 3 | 0 | 0 | 1 | 2 | 0.08 | 3.08 | 0° |
| waves d0.5 | 3 | 3 | 0 | 0 | 0 | 4.29 | 4.62 | 3° |
| waves d1 | 3 | 3 | 0 | 0 | 0 | 4.06 | 4.37 | 1° |
| perlin d0.5 | 3 | 3 | 0 | 0 | 0 | 4.44 | 4.75 | 10° |
| perlin d1 | 3 | 3 | 0 | 0 | 0 | 4.40 | 4.72 | 2° |
| steps d0.5 | 3 | 2 | 0 | 1 | 0 | 3.33 | 5.02 | 58° |
| steps d1 | 3 | 0 | 2 | 1 | 0 | 3.26 | 4.64 | 11° |
| washboard d0.5 | 3 | 3 | 0 | 0 | 0 | 4.33 | 5.02 | 25° |
| washboard d1 | 3 | 3 | 0 | 0 | 0 | 3.95 | 5.02 | 13° |
| rubble d0.5 | 3 | 3 | 0 | 0 | 0 | 4.31 | 5.02 | 15° |
| rubble d1 | 3 | 3 | 0 | 0 | 0 | 3.96 | 5.02 | 19° |
| side_slope d0.5 | 3 | 3 | 0 | 0 | 0 | 4.08 | 4.52 | 4° |
| side_slope d1 | 3 | 3 | 0 | 0 | 0 | 3.61 | 4.17 | 4° |
| ridges d0.5 | 3 | 3 | 0 | 0 | 0 | 3.88 | 4.31 | 4° |
| ridges d1 | 3 | 3 | 0 | 0 | 0 | 3.37 | 4.97 | 7° |

## Compared with the other final models (same 70 runs)

| | p8_4400 | p8_4400_mirror | **p10_400** | Soumil soup (reference) |
|---|---|---|---|---|
| Fell | 4 | **0** | 3 | 6 |
| Trunk / stall | 2 / 6 | 3 / 5 | 4 / 4 | 13 / 3 |
| Flat avg / top at 6 m/s | 4.48 / 4.88 | 4.49 / 4.78 | 4.73 / 5.02 | 5.48 / 5.92 |
| Terrain average | 3.37 | 3.27 | **3.52** | 3.60 |
| Heading mean / max | 25° / 120° | 13° / 95° | 13° / 137° | 28° / 300° |

## Known limitations

- **Falls on the hardest terrain:** obstacles d1 (1 of 3) and steps d1 (2 of 3), where p8_4400_mirror did not fall.
- **Stairs:** climbs one d0.5 staircase out of three; stalls on the rest.
- Top speed 5.0 m/s, still below the 6–7 m/s target.
