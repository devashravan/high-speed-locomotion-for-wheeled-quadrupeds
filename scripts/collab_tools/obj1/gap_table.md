# Objective 1 baseline: training simulator (mjlab, MuJoCo-Warp) vs our evaluator (MuJoCo CPU)

Flat, no sensor noise, flipped braking, measured leg law, 1 s settle then 10 s. peak = signed extremum on the commanded axis over 0-10 s; late = mean over 6-10 s. Flag = |gap| > max(0.10, 5 %) (speed) or > 0.10 rad/s (yaw).

| checkpoint | delay | row | training sim peak / late | evaluator peak / late | gap late (train - eval) | flag |
|---|---|---|---|---|---|---|
| m17a | 0 ms | stand | +0.004 / +0.000 | +0.004 / +0.000 | -0.000 | no |
| m17a | 0 ms | vx1 | +0.995 / +0.988 | +0.992 / +0.991 | -0.003 | no |
| m17a | 0 ms | vx4 | +3.951 / +3.894 | +3.952 / +3.912 | -0.018 | no |
| m17a | 0 ms | vx7 | +6.612 / +6.480 | +6.915 / +6.800 | -0.320 | no |
| m17a | 0 ms | vxm1 | -1.070 / -0.974 | -1.063 / -0.980 | +0.006 | no |
| m17a | 0 ms | vy05 | +0.575 / +0.509 | +0.579 / +0.515 | -0.006 | no |
| m17a | 0 ms | wz1 | +1.099 / +0.893 | +1.100 / +0.898 | -0.005 | no |
| m17a | 20 ms | vx4 | +4.404 / +4.302 | +4.380 / +4.312 | -0.010 | no |
| m17a | 20 ms | vx7 | +6.317 / +6.008 | +6.334 / +6.245 | -0.237 | no |
| s3d | 0 ms | stand | -0.007 / -0.007 | -0.002 / -0.002 | -0.005 | no |
| s3d | 0 ms | vx1 | +0.845 / +0.799 | +0.861 / +0.813 | -0.014 | no |
| s3d | 0 ms | vx4 | +3.356 / +3.315 | +3.357 / +3.337 | -0.021 | no |
| s3d | 0 ms | vx7 | +6.216 / +6.076 | +6.170 / +6.109 | -0.033 | no |
| s3d | 0 ms | vxm1 | -0.446 / -0.394 | -0.437 / -0.394 | +0.000 | no |
| s3d | 0 ms | vy05 | +0.172 / +0.002 | +0.133 / +0.000 | +0.002 | no |
| s3d | 0 ms | wz1 | +1.246 / +0.953 | +1.266 / +0.962 | -0.009 | no |
| s3d | 20 ms | vx4 | +3.733 / +3.665 | +3.716 / +3.672 | -0.007 | no |
| s3d | 20 ms | vx7 | +6.264 / +6.132 | +6.290 / +6.202 | -0.070 | no |

Repeat runs (vx4, vx7, 0 ms): training sim is not bit-repeatable on GPU; the evaluator is.

- m17a vx4: training sim late 3.894 / 3.873; evaluator 3.912 / 3.912
- m17a vx7: training sim late 6.480 / 6.498; evaluator 6.800 / 6.800
- s3d vx4: training sim late 3.315 / 3.333; evaluator 3.337 / 3.337
- s3d vx7: training sim late 6.076 / 6.135; evaluator 6.109 / 6.109
