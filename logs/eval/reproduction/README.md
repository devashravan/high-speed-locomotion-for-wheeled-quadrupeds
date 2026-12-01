# Reproduction of m14 from this repository

A fresh clone of this branch, `bash train/run_stage.sh 53_m14` (310 updates from `checkpoints/52_m13/model_2980.pt`,
4096 envs, one RTX 4070 SUPER, 33 min), then the same screen as the shipped `final.pt` on the same seeds.
Label `r14` = the re-run, `m14` = the shipped policy.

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

GPU training is not bit-exact, so the re-run is a different sample of the same recipe. It matches within run-to-run
noise, except the braking-push case: it sits near the edge for this model family (stage 52, m13, failed it the same way).
