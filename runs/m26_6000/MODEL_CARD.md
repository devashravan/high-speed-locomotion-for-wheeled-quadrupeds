# m26 @6000 — BEST m26 checkpoint (objective 5, wheel actual max speed 33-35 rad/s)

Chosen 4 Dec ~04:40 from the full 12-seed battery (W 35 / 34 / 33, every zero5 cell) on all saved m26 checkpoints:

| ckpt | failures (of 468) | self-contacts | falls | unfinished | dash failures | blocks failures | 100 m W 35/34/33 (s) | peak W 35/34/33 | slope 15 up W 34 |
|---|---|---|---|---|---|---|---|---|---|
| 5700 | 8 | 4 | 3 | 1 | 0 | 8 | 17.28/17.52/17.79 | 6.542/6.466/6.390 | 2.98 |
| 5800 | 8 | 4 | 3 | 1 | 1 | 7 | 17.31/17.60/17.83 | 6.530/6.442/6.373 | 2.90 |
| 5900 | 12 | 4 | 3 | 5 | 0 | 12 | 17.31/17.55/17.83 | 6.526/6.450/6.362 | 2.89 |
| **6000** | **5** | **2** | **1** | 2 | **0** | **5** | **17.27/17.51/17.80** | **6.545/6.470/6.374** | 2.90 |
| 6050 (final) | 11 | 5 | 0 | 6 | 1 | 10 | 17.33/17.55/17.81 | 6.538/6.453/6.379 | 2.88 |

@6000: 20 ms dash 17.99 / 18.18 / 18.41 s, min wheel gap 250 mm, wheel above W 18 / 20 / 22 % of the dash.
Known weaknesses: stride stops below W ~30 (rolling only), slow launch (first leg lift ~1.0-1.2 s after a 0 -> 7
command, 3 -> 6 m/s takes ~3.2 s), fails the 95 % / 35 % motor rule.

## Files
| file | what |
|---|---|
| `model_6000_jit.pt` | policy to run (TorchScript),  |
| `model_6000.pt` | raw training checkpoint (actor + critic + optimiser), for resuming |
| `deploy.yaml` | unchanged from m22 (no kp / kd / actuator changes) |
| `params/` | agent.yaml, env.yaml, plus the patches and setup used (`patch_m24.py`, `patch_m26.py`, `m26_setup.sh`), the evaluator patch `patch_wheel_w.py`, and the teacher wrapper `gsat.py` (g1) |

## Lineage
m22 @5342 (trained at the old 40 rad/s wheel) -> m25 @5651 (copy of teacher g1, wheel 36 -> 33-35) -> **m26**
(400 updates from m25 @5651).

## How the 33-35 wheel is modelled
Only the wheel joint damping changes: d(W) = (14 (1 - W/45) - 0.2) / W, so free spin settles at W
(W 35 / 34 / 33 -> 0.0832 / 0.0948 / 0.1071; kit 40 -> 0.0339). Stall 14 N m, no-load 45 rad/s, wheel kd 0.5,
action clip and deploy.yaml unchanged. There is no hard clamp: the ground can still drive a wheel above W.
To evaluate at W, set `XT_WHEEL_W=W` in the patched `eval_obj4.py`.

## m26 training settings
- Each env draws W at reset: 33-35 rad/s for 80 % of resets, 31.5 or 37.5 for the other 20 % (`XT_W5_OUT=0.2,31.5,37.5`).
- Copy stage (TrackBCPPO, lambda 1000) from teacher g1 (m22 + `gsat.py`) on flat straight rows AND on climbing rows
  (`XT_W6_SLOPE_TEACH=1`), turn teacher f112.

