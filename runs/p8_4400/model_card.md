# p8_4400: Phase 8, iteration 4400

Blind wheeled-legged locomotion policy for DHAV-1W. Phase 8 training (imitation-relaxation trot, terrain-local
speed limits, straight-line hold), iteration 4400. The most stable policy we trained, with one flaw: it
does not hold a straight heading at speed.

| File | What it is |
|---|---|
| `model_4400.pt` | rsl_rl checkpoint (actor, critic, optimizer, speed grid and terrain levels in `xt_curriculum` / `xt_terrain`) |
| `model_4400_jit.pt` | TorchScript export for deployment; the gait clock is inside the file |
| `params/` | `deploy.yaml`, `agent.yaml`, `env.yaml` of the training run `2026-11-11_17-46-59_p8` |
| `tests/sprint_70.csv` | raw results of the 70-run MuJoCo sprint below |
| `Changes.md` | what Phase 8 changed and why |

## Training

| | |
|---|---|
| Task | `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase8` (`scripts/train_phase8.sh`, design in `docs/phase8.md`) |
| Algorithm | adaptive PPO (`AdaptivePPO`): CaT soft terminations, extrinsics regression, left-right mirror augmentation |
| Actor | `PhaseAdaptiveModel`: 1440-d input (60 × 24 history), TCN encoder → 32-d latent, velocity estimator, MLP 512-256-128 → 16 actions, trot clock `[sin, cos]`, wheel feed-forward |
| Envs / iterations | 4096 envs on mars, iteration 4400 |
| Stack | mjlab 1.5.3, rsl_rl 5.4.0, mujoco-warp 3.10 |
| Terrains | 13 types × 20 rows (flat, random_rough, pyramid slope and inverse, obstacles, stairs, waves, perlin, steps, washboard, rubble, side_slope, ridges) |
| Speed limits at 4400 | flat easy → hard 5.4 / 5.1 / 4.8 / 3.93 m/s; per-cell fall share at the limit 2.5–27 % |

## Deploy contract

Same as every phase since Phase 4: 60 × 24 blind input, 16 actions (12 leg joints, 4 wheels), one
TorchScript file. The order of inputs and scales is in `params/deploy.yaml`.

```bash
python scripts/sprint_eval_dhav1w.py -p runs/p8_4400/model_4400_jit.pt --vmax 6.0
```

```bash
/opt/anaconda3/envs/dhav/bin/mjpython scripts/sprint_eval_dhav1w.py -p runs/p8_4400/model_4400_jit.pt --vmax 6.0 --viewer --only flat_v6
```

## Results: 70-run MuJoCo sprint (`scripts/sprint_eval_dhav1w.py`, defaults)

Each run is a 100 m sprint from standing at full stick (vx = 6 m/s; flat also at 4, 5 and 6.5 m/s).
11 terrains × difficulty 0.5 / 1.0 × 3 seeds. "trunk" = body touched the ground, "stall" = did not reach
100 m in 75 s.

**Totals: 4 fell, 2 trunk, 6 stall. Flat 4.48 m/s average / 4.88 top at 6 m/s. Mean heading change 25°, up to 120°.**

| Run set | Runs | ok | fell | trunk | stall | avg m/s | top m/s | mean heading change |
|---|---|---|---|---|---|---|---|---|
| flat | 4 | 4 | 0 | 0 | 0 | 4.19 | 4.88 | 57° |
| random_rough d0.5 | 3 | 3 | 0 | 0 | 0 | 3.52 | 3.98 | 9° |
| random_rough d1 | 3 | 3 | 0 | 0 | 0 | 2.93 | 4.87 | 85° |
| slope d0.5 | 3 | 3 | 0 | 0 | 0 | 3.01 | 3.93 | 4° |
| slope d1 | 3 | 0 | 3 | 0 | 0 | 1.64 | 4.63 | 66° |
| obstacles d0.5 | 3 | 3 | 0 | 0 | 0 | 3.64 | 4.87 | 30° |
| obstacles d1 | 3 | 2 | 1 | 0 | 0 | 3.28 | 4.88 | 61° |
| stairs d0.5 | 3 | 0 | 0 | 0 | 3 | 0.64 | 3.12 | 10° |
| stairs d1 | 3 | 0 | 0 | 0 | 3 | 0.18 | 3.11 | 20° |
| waves d0.5 | 3 | 3 | 0 | 0 | 0 | 4.25 | 4.54 | 2° |
| waves d1 | 3 | 3 | 0 | 0 | 0 | 3.99 | 4.24 | 1° |
| perlin d0.5 | 3 | 3 | 0 | 0 | 0 | 4.41 | 4.87 | 28° |
| perlin d1 | 3 | 3 | 0 | 0 | 0 | 4.34 | 4.88 | 36° |
| steps d0.5 | 3 | 3 | 0 | 0 | 0 | 3.83 | 4.89 | 35° |
| steps d1 | 3 | 1 | 0 | 2 | 0 | 3.61 | 4.88 | 67° |
| washboard d0.5 | 3 | 3 | 0 | 0 | 0 | 4.28 | 4.62 | 0° |
| washboard d1 | 3 | 3 | 0 | 0 | 0 | 3.80 | 4.26 | 8° |
| rubble d0.5 | 3 | 3 | 0 | 0 | 0 | 4.16 | 4.84 | 16° |
| rubble d1 | 3 | 3 | 0 | 0 | 0 | 3.75 | 4.73 | 5° |
| side_slope d0.5 | 3 | 3 | 0 | 0 | 0 | 4.10 | 4.45 | 1° |
| side_slope d1 | 3 | 3 | 0 | 0 | 0 | 3.68 | 4.23 | 1° |
| ridges d0.5 | 3 | 3 | 0 | 0 | 0 | 3.79 | 4.27 | 8° |
| ridges d1 | 3 | 3 | 0 | 0 | 0 | 3.24 | 4.87 | 14° |

## Known limitations

- **Heading:** turns 42–78° during a straight flat sprint even though nothing asks it to turn. Fixed without
  retraining by the mirror wrapper in `runs/p8_4400_mirror`.
- **Steepest slope (d1):** all three runs fell.
- **Stairs:** does not climb at a 6 m/s stick (stalls at the first steps).
- Top speed about 4.9 m/s, below the 6–7 m/s target.
