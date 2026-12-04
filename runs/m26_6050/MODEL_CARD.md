# m26 @6050 — objective 5 (wheel actual max speed 33-35 rad/s)

Trained on Mars, 4 Dec 2026, 01:53-~03:10, run dir
`~/claude_stab/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_01-53-36_m26`.

## Files
| file | what |
|---|---|
| `model_6050_jit.pt` | policy to run (TorchScript), md5 `06d24fc40a20ce6e803a195a45c6e776` (= `collab/obj5/pk/m26/final.pt`) |
| `model_6050.pt` | raw training checkpoint (actor + critic + optimiser), for resuming |
| `alt_5900/model_5900_jit.pt` | earlier iteration, md5 `6e80c75cef7cbdb744e8336494b15a88` (evaluated next to the final) |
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

## Status (12-seed evaluation finished 4 Dec 02:45, W 35 / 34 / 33)
| | m26 @6050 | m25 @5651 | g1 (m22 + wrapper) |
|---|---|---|---|
| peak, 0 ms | 6.54 / 6.45 / 6.38 | 6.52 / 6.44 / 6.35 | 6.53 / 6.46 / 6.37 |
| 100 m, 0 ms (s) | 17.33 / 17.55 / 17.81 | 17.42 / 17.75 / 18.21 | 17.30 / 17.48 / 17.71 |
| 100 m, 20 ms (s) | 18.03 / 18.24 / 18.46 | 18.18 / 18.46 / 18.86 | 18.03 / 18.21 / 18.41 |
| slope 15 / 25 deg up (m/s, W 34) | 2.88 / 1.64 | 1.99 / 1.12 | 3.06 / 1.64 |
| turn wz (W 34) | 0.49 | 0.48 | 0.41 |
| blocks 10 cm failures (of 36) | 10 (4 self-contacts) | 7 (2) | 12 (1) |
| flat dash failures | 1/36 (self-contact, W 35 seed 4, 0 ms) | 0 | 0 |
| min wheel gap, dash (mm) | 251-257 | 248-251 | 257-262 |
| wheel above W, dash | 16 / 18 / 21 % | 17 / 18 / 19 % | 16 / 16 / 17 % |

@5900 (dash only): same speed as @6050 within 0.02 m/s, no failures.
Still fails the team lead's motor rule (every joint >= 95 % of its limit for < 35 % of the whole dash).
