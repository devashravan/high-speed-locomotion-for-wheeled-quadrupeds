# 31: football-ground robustness and self-contacts, facts (1 Dec 2026, 15:50)

Owner (1 Dec afternoon): r9tb @89 is better than r7t2; reduce its self-collisions / contacts; the hardware run is on a
FOOTBALL GROUND: check how robust the 100 m dash is on football-ground-type terrain and improve for that scenario.
Plan with Codex, then train. Rules as before: no abrupt changes, gait must not degrade, 15-20 ms delay is the target.

## Current policy
r9tb @89 (plans 29 / 30): r7t2's trainer (R7BCPPO: r6 lateral + r5 per-delay mid-speed teacher, table cal_r6a2_70) +
sprint teacher ld30-on-r7t2 (rows cmd >= 6.5, weight 3), started from r9sb @89, BC anchor r7t2 @70, lambda 100.
Flat gate, flip law: 100 m 16.59 / 16.68 s at 15 / 20 ms (r7t2 16.84 / 16.94).

## Self-contacts (gate + multi-seed, ~800 runs per policy)
Almost all self-contacts are SAME-SIDE FRONT-REAR WHEEL contacts (FL-RL, FR-RR): r9tb 42 runs, r7t2 31. Body
contacts are calf_collision3 (knee) on obstacles / payload stops, equal for both. Same-side axle gap from joint angles
(FK in pwrap_of._side_gap; wheel diameter 0.172): clean 15 / 20 ms dashes min 0.24 m; contact runs dip to 0.15-0.17
(obstacles step / blocks / mixed, kp 1.2 + 30 ms, 40 ms).
Wheel guard (no training; pwrap_of pg*: cap the knee lead / shift thighs when the predicted gap < 0.22-0.24 and
closing) on r9tb: WORSE: plain dashes 18-21/24 clean (24/24 base), wheel speed peak 46-53 rad/s, 30 ms dash
17.6-21.5 s, obstacles 9-11/18 (12). Rejected.

## Football-ground battery (eval_critic/run_grass_battery.py, v2), 100 m, command 7, 15 / 20 ms, 4 seeds, flip law
Grip: wheel friction random per metre, dry U[0.5, 0.8], wet U[0.3, 0.55]. Surface: firm (MJCF: solref 0.02 1,
rolling 0.01 = rolling resistance ~0.12 x load), turf (solref 0.04 1.5, rolling 0.015; ~30 mm max sprint sinkage),
long / wet turf (same, rolling 0.02). Field: flat or 2 cm bumps.
| | r9tb @89 | r7t2 @70 | m13 @2980 |
|---|---|---|---|
| finished / falls (96 runs) | 96 / 0 | 96 / 0 | 96 / 0 |
| 100 m dry firm / turf / long, flat | 16.70 / 17.39 / 18.46 | 16.99 / 17.49 / 18.73 | 17.36 / 18.43 / 20.60 |
| 100 m wet long bumpy (worst) | 19.91 | 20.29 | 25.09 |
| runs with a self-contact (wheel-wheel) | 44 | 35 | 4 |
Self-contacts appear on every condition except firm flat. Gap on turf: r9tb min 0.17 (p1 0.20), m13 0.21-0.25 (p1
0.24-0.27); firm both ~0.25. r9tb's front thigh swings further back on turf (mean 47-49 deg vs 44 on firm); m13 rises
(height 0.43-0.45 vs 0.41-0.42) and shortens the rear stroke (rear thigh 50-56 vs 62-63 deg).
Calibration: rolling 0.015 / 0.02 / 0.03 cost 0.43 / 0.81 / 1.6 m/s of held speed (the grass slowdown); MuJoCo
softness alone makes the robot faster (less impact loss), so softness tests stability under sinkage only. The real
rolling resistance of the field is unknown (a coast-down test on the field would give it).
v1 (solref 0.08 / 0.10, rolling 0.02 / 0.03) was too soft: ~85 mm sprint sinkage, the knee geom touched the ground.

## Training env today (r7 env = r6 env)
Wheel friction per env U(0.04, 1.5) at startup; rough tiles share 0.25; episode ends on any wheel-wheel contact
(all tiles); tuckx penalty (rear axle not too far back) on a speed band. No rolling-resistance or softness variation.
mjlab can randomise geom_friction axis 2 (rolling) per env, and geom_solref per env through a custom event
(@requires_model_fields("geom_solref") + dr._core._randomize_model_field). Lesson of r8l: under BC lambda 100 to a
frozen anchor, reward / env-only changes barely move the policy; teachers (wrappers) on selected rows do.
GPUs 1 and 3 free (GPU 0 shared with another job).
