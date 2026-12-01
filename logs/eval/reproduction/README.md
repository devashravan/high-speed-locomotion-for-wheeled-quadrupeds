# Reproduction of the last two links from this repository

Each link was re-trained from a fresh clone of this branch with `bash train/run_stage.sh <stage>` (4096 envs, one RTX
4070 SUPER, about 33 min), then screened against the shipped checkpoint on the same seeds with the scenario evaluator
(`eval/README.md`): 100 m dash at 36 noise seeds and 0 / 10 / 20 / 30 ms delay, posture, motor-limit use, obstacle group
(6 seeds), pushes + sim-to-real (3 seeds), payload (3 seeds). In the files, `r14` / `r13` = the re-run, `m14` / `m13` = shipped.

GPU training is not bit-exact, so a re-run is a different sample of the same recipe.

## Stage 53: m13 @2980 -> m14 @3289 (`final.pt`)

| | shipped m14 | re-run |
|---|---|---|
| peak 0 / 10 / 20 / 30 ms (m/s) | 6.475 / 6.527 / 6.363 / 6.143 | 6.487 / 6.525 / 6.364 / 6.143 |
| 100 m 0 / 10 / 20 / 30 ms (s) | 17.31 / 17.02 / 17.36 / 18.84 | 17.29 / 17.02 / 17.36 / 18.89 |
| same-side wheel distance 0 / 10 / 20 ms (mm) | 288.1 / 259.1 / 246.1 | 287.6 / 257.9 / 245.8 |
| launch dip, sprint pitch | 3.8, -2.0 deg | 3.8, -2.0 deg |
| wheel / knee / thigh asked >= 95 % of limit, command 7 | 27.5 / 53.3 / 16.1 % | 26.4 / 53.1 / 17.5 % |
| obstacle group | 96 / 108 | 98 / 108 |
| payload group | 21 / 21 | 21 / 21 |
| pushes + sim-to-real | 96 / 102, no fall | 94 / 102, one fall (front push while braking from top speed, 1 of 3 seeds) |

## Stage 52: m12 @2740 -> m13 @2980

| | shipped m13 | re-run |
|---|---|---|
| peak 0 / 10 / 20 / 30 ms (m/s) | 6.422 / 6.488 / 6.345 / 6.133 | 6.420 / 6.488 / 6.346 / 6.142 |
| 100 m 0 / 10 / 20 / 30 ms (s) | 17.43 / 17.11 / 17.40 / 18.89 | 17.42 / 17.11 / 17.40 / 18.85 |
| same-side wheel distance 0 / 10 / 20 ms (mm) | 287.0 / 257.9 / 243.5 | 283.4 / 260.3 / 240.3 |
| launch dip, sprint pitch | 3.7, -2.1 deg | 3.7, -2.0 deg |
| wheel / knee / thigh asked >= 95 % of limit, command 7 | 24.0 / 52.5 / 16.7 % | 24.6 / 52.0 / 16.8 % |
| obstacle group | 94 / 108 | 87 / 108 |
| payload group | 21 / 21 | 21 / 21 |
| pushes + sim-to-real | 95 / 102, one fall (front push while braking) | 96 / 102, no fall |

Both re-runs match the shipped checkpoints on the dash, posture and motor use within run-to-run noise. The cases that
differ are the ones at the edge for this model family: the braking-push case (it fell in the shipped m13 and in the
m14 re-run, not in the shipped m14 or the m13 re-run) and the obstacle group (+2 for the m14 re-run, -7 for the m13 re-run).
