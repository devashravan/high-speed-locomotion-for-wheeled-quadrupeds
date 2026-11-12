# p8_4400_mirror: Phase 8 iteration 4400 with a mirror-symmetric actor

`runs/p8_4400/model_4400.pt` wrapped in Soumil's mirror-symmetric actor, **with no further training**.
Same weights, same deploy contract; the mirror removes the left-right bias that made p8_4400 turn 42–78°
on a straight sprint. The steadiest model we have: **no falls in 70 sprint runs**.

| File | What it is |
|---|---|
| `model_4400_mirror_jit.pt` | TorchScript export of `MirrorPhaseAdaptiveModel` with the model_4400 weights; gait clock and mirror are inside the file |
| `params/` | `deploy.yaml`, `agent.yaml`, `env.yaml` of the Phase 8 run (input layout unchanged) |
| `tests/sprint_70.csv` | raw results of the 70-run MuJoCo sprint below |
| `Changes.md` | what the mirror changes |

The rsl_rl weights are `runs/p8_4400/model_4400.pt` (not copied again).

## How it works

The deployed action is the average of the policy and its mirror image:

μ(s) = ½ [ f(s) + M_a f(M_s s) ]

`M_s` mirrors the 60 × 24 input left ↔ right (the trot clock mirrors as `[sin, cos] → [−sin, −cos]`),
`M_a` mirrors the 16 actions. By construction μ(M_s s) = M_a μ(s): a mirrored situation gets exactly the
mirrored action, so the policy cannot prefer turning one way. Implementation:
`xterra_loco/mjlab/rl/phase10_model.py` (`MirrorPhaseAdaptiveModel`, maps from `rl/symmetry.py`).
Both branches run as one batch, so the cost is one forward pass of twice the batch.

Rebuild the file:

```bash
python scripts/test_phase10.py --ckpt runs/p8_4400/model_4400.pt --export runs/p8_4400_mirror/model_4400_mirror_jit.pt
```

Watch it:

```bash
/opt/anaconda3/envs/dhav/bin/mjpython scripts/sprint_eval_dhav1w.py -p runs/p8_4400_mirror/model_4400_mirror_jit.pt --vmax 6.0 --viewer --only flat_v6
```

## Results: 70-run MuJoCo sprint (`scripts/sprint_eval_dhav1w.py`, defaults)

100 m sprint from standing at full stick (vx = 6 m/s; flat also 4, 5, 6.5 m/s), 11 terrains ×
difficulty 0.5 / 1.0 × 3 seeds.

**Totals: 0 fell, 3 trunk, 5 stall. Flat 4.49 m/s average / 4.78 top at 6 m/s. Mean heading change 13°, up to 95°.**

| Run set | Runs | ok | fell | trunk | stall | avg m/s | top m/s | mean heading change |
|---|---|---|---|---|---|---|---|---|
| flat | 4 | 4 | 0 | 0 | 0 | 4.28 | 4.78 | 0° |
| random_rough d0.5 | 3 | 3 | 0 | 0 | 0 | 3.71 | 4.79 | 11° |
| random_rough d1 | 3 | 3 | 0 | 0 | 0 | 2.59 | 4.78 | 24° |
| slope d0.5 | 3 | 3 | 0 | 0 | 0 | 2.92 | 3.80 | 0° |
| slope d1 | 3 | 3 | 0 | 0 | 0 | 2.35 | 4.63 | 1° |
| obstacles d0.5 | 3 | 3 | 0 | 0 | 0 | 3.60 | 4.54 | 14° |
| obstacles d1 | 3 | 2 | 0 | 1 | 0 | 3.46 | 4.79 | 53° |
| stairs d0.5 | 3 | 0 | 0 | 0 | 3 | 0.20 | 3.03 | 0° |
| stairs d1 | 3 | 0 | 0 | 1 | 2 | 0.08 | 3.03 | 0° |
| waves d0.5 | 3 | 3 | 0 | 0 | 0 | 4.13 | 4.42 | 7° |
| waves d1 | 3 | 3 | 0 | 0 | 0 | 3.87 | 4.17 | 3° |
| perlin d0.5 | 3 | 3 | 0 | 0 | 0 | 4.32 | 4.63 | 8° |
| perlin d1 | 3 | 3 | 0 | 0 | 0 | 4.26 | 4.59 | 8° |
| steps d0.5 | 3 | 3 | 0 | 0 | 0 | 3.87 | 4.79 | 8° |
| steps d1 | 3 | 2 | 0 | 1 | 0 | 3.05 | 4.78 | 57° |
| washboard d0.5 | 3 | 3 | 0 | 0 | 0 | 4.12 | 4.41 | 2° |
| washboard d1 | 3 | 3 | 0 | 0 | 0 | 3.79 | 4.03 | 2° |
| rubble d0.5 | 3 | 3 | 0 | 0 | 0 | 4.08 | 4.78 | 10° |
| rubble d1 | 3 | 3 | 0 | 0 | 0 | 3.71 | 4.78 | 13° |
| side_slope d0.5 | 3 | 3 | 0 | 0 | 0 | 3.91 | 4.33 | 1° |
| side_slope d1 | 3 | 3 | 0 | 0 | 0 | 3.01 | 4.80 | 67° |
| ridges d0.5 | 3 | 3 | 0 | 0 | 0 | 3.74 | 4.74 | 13° |
| ridges d1 | 3 | 3 | 0 | 0 | 0 | 3.12 | 3.61 | 8° |

## Known limitations

- **Stairs:** does not climb at a 6 m/s stick (5 stalls, 1 trunk touch).
- **Hardest obstacles, steps and side slope:** heading still changes 53–67° (the terrain itself is not
  symmetric; the mirror only removes the policy's own bias).
- Same top speed as p8_4400 (about 4.8 m/s).
