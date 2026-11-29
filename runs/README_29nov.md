# Packages added on 29 Nov 2026

Each folder holds `model_<N>_jit.pt` (TorchScript policy, 360 -> 16), `model_<N>.pt` (training checkpoint) and
`params/` (`deploy.yaml` = the file of `runs/all_obj`, forward command limit 7.0, gains and actuator values unchanged;
`agent.yaml` / `env.yaml` of the training run). Numbers: team evaluator, measured leg curve, plateau braking, sensor
noise on; peak at 0 / 30 ms action delay. Details and every table: `plans/speed_final_plan.md`, `CHANGES.md`.

| folder | what it is | peak 0 / 30 ms | battery x 3 seeds | notes |
|---|---|---|---|---|
| `all_obj` | p2 @2160, the shipped policy | 6.049 / 6.025 | 87 / 86 / 87 | reference |
| `s3a_2240_c70` | p2 + sprint teacher (rear fold, front knee shorter) | 6.097 / 6.170 | 86 / 87 / 87 | full gate passed |
| `s3b_2260_c70` | p2 + sprint teacher (rear fold, rear knee straighter) | 6.165 / 6.146 | 87 / 85 / 86 | pitch -2.2, flat wheel distance 5 mm under p2 |
| `s3c_2260_c70` | p2 + sprint teacher (both corrections) | 6.110 / 6.144 | not run | clean posture; 2 of 12 block runs with a wheel contact |
| `s3d_2270` (+ `.zip`) | s3b @2260 + thigh sweep and front knee correction | 6.139 / 6.101 | not run | fastest model with every posture limit kept (12 seeds) |
| `m1_2340_c70` | p2 + the 26 Nov fast sprint in ONE network | 6.561 / 6.463 | 83 / 79 / 81 | obstacles 46 of 54 |
| `m1_2460_c70` | same run, later checkpoint | 6.523 / 6.472 | 83 / 83 / 85 | obstacles 53 of 54; fails top-speed side pushes; launch dip 4.4 deg |
| `tqwa_750_c70` | the 26 Nov fast network (clone line, wheel cap learned): the sprint donor of m1 | 6.505 / 6.558 | 76 / 76 / 73 | not a candidate: push group and obstacles |
| `teacher_m1_handover` | `model_jit.pt` only: the hand-over wrapper m1 was trained to copy (p2 + command-gated donor, hips 0.03 rad out) | 6.482 / 6.521 | not run | a hand-made switch between two networks, never to be shipped |

Not measured for any of these: training or evaluation under the flipped braking law with a trained fix (see
`CHANGES.md`); `m1` and `s3c` / `s3d` have no turning / braking table yet.
