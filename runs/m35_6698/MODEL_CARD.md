# m35 @6698 (4 Dec 2026, objective 5: wheel limit 33-35 rad/s) — final checkpoint of run m35, best so far

Trained on Mars from m34 @6399 for 300 updates (6399 -> 6698). The setup is the same as `runs/m35_6500` (that README
explains the teacher rt3q10, with the team lead's proportional shake rule, and the teacher rows). This is the run's final
save; there is no model_6699.

## Results

Battery: `params/zero5_m35_6698.json`. 12 seeds per cell, measured leg curve, mirrored braking. Motor rules:
`params/motor_rules_6698.txt` (laptop physics-rate logs).

| | m34 @6399 | m35 @6500 | **m35 @6698** |
|---|---|---|---|
| motor rules (9 dashes, W 33-35) | 9 / 9 | 9 / 9 | **9 / 9** (knee 32.8-34.8 %, wheel 20.5-29.9 %) |
| 100 m, W 35 / 34 / 33 / 28 | 17.65 / 17.85 / 18.08 / 19.93 s | 17.64 / 17.85 / 18.09 / 19.95 | **17.62 / 17.84 / 18.06 / 19.80** |
| peak, W 35 / 34 / 33 | 6.390 / 6.325 / 6.259 | 6.396 / 6.341 / 6.254 | 6.408 / 6.330 / 6.263 |
| 15 deg uphill, W 35 / 34 / 33 | 2.70 / 2.62 / 2.54 m/s | 3.52 / 3.45 / 3.39 | **3.54 / 3.48 / 3.42** |
| 25 deg uphill, W 35 / 34 / 33 | 1.60 / 1.57 / 1.54 | 2.19 / 2.15 / 2.11 | **2.17 / 2.14 / 2.10** |
| blocks 10 cm falls, W 35 / 34 / 33 | 2 / 4 / 3 = 9 / 36 | 3 / 2 / 3 = 8 / 36 | **1 / 0 / 3 = 4 / 36** |
| blocks 10 cm mean speed, W 35 / 34 / 33 | about 2.0 m/s | about 2.0 | 2.06 / 2.03 / 1.96 |
| push wheel gap, W 34 / 33 | 227.1 / 216.5 mm | 207.6 / 211.1 (below m34) | **227.4 / 227.4** |
| dash wheel gap, W 35 / 34 / 33 | 286.7 / 285.3 / 286.6 | 287.4 / 286.0 / 281.2 | 289.2 / 287.3 / 288.4 |
| uneven 2 / 4 / 6 cm at command 7 (W 34) | 4.81 / 2.88 / 2.48 m/s | 4.69 / 2.90 / 2.47 | 4.87 / 2.99 / 2.49 |
| blocks 5 cm at command 7 (W 34) | 2.56 | 2.58 | 2.57 |
| payload 10 kg: centred / forward / side / on 4 cm | 4.90 / 4.76 / 4.66 / 2.85 | 4.84 / 4.68 / 4.59 / 2.84 | 4.87 / 4.72 / 4.66 / 2.83 |
| commands 2-6 (W 34) | 2.00 / 2.88 / 4.03 / 4.75 / 5.60 | 1.98 / 2.91 / 4.04 / 4.75 / 5.56 | 2.00 / 2.89 / 4.04 / 4.75 / 5.56 |
| 20 ms dash (W 34, laptop s1) | 19.15 s | 19.10 | 19.04 |
| failures outside blocks | 0 | 0 | 0 |

The gates (`params/m35_gates.py`) fail only on rough-ground speed: 4 cm uneven 2.99 against the gate of 3.2, and 5 cm
blocks 2.57 against 2.7.

**Not fixed: speed on rough ground.** The team lead's targets are a mean of 3.0-3.5 m/s on 10 cm blocks and clearly
faster on mild rough ground. Every model averages about 2 m/s on 10 cm blocks at any command from 3 to 7.

The laptop physics logs (`collab/obj5/gait_compare.py`) show why. On blocks, m35 stays in its launch / rolling regime:
- airborne 2 % of the time;
- legs nearly still;
- wheels at 27 rad/s.

teammate A's Robust3 runs over the same blocks at 3.8-4.7 m/s, airborne 36-47 %, with big leg swings. It has self-contacts
and falls. A faster rough-ground gait needs training. That is the next run.

## Files

| file | what it is |
|---|---|
| `model_6698.pt` | checkpoint |
| `model_6698_jit.pt` | policy, md5 040c944975c213049accc1663901f191 |
| `deploy.yaml` | the deploy configuration used in every test (md5 b3ab10a6..., same as m34 / m26; gains unchanged) |
| `params/deploy_written_by_training.yaml` | training's copy; it differs only in the command range (lin_vel_x up to 4.25) |
| `params/` | stage environment, patches, teacher, gate tools, battery and motor-rule results |

Viewer: `.\scripts\view.ps1 -Model m35 -W 34 -Course dash -Speed 7` (`m35` = this checkpoint; `m35a` = @6500).
