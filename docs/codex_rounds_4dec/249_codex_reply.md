# m31 decision

**Reject m30 @6100 as the parent.** Its 0.24 s W34 dash gain costs 13.2 mm of minimum wheel separation. The W33 push loses 17.0 mm. Start from a later m30 only if its full battery clears the frozen m26 @6000 gap reference. Otherwise start from m26 @6000.

**1. Teach the wheel cap. Compare knee labels with a student-side cost.** On X6 at W34, wheel-only takes worst-wheel duty from about 96% to 32% for 0.28–0.32 s per 100 m. Combined xr1185 gives knee 31.9/31.7% and wheel 31.5/30.6% on seeds 1/2. Use it as the control. Screen W33 before choosing wheel settings. At that W, xr119 reaches 34.8% wheel duty. Try lowering the 29 rad/s onset as well as varying alpha. Apply new labels on straight flat unloaded sprint rows first. Keep m30’s climbing labels until the capped teacher clears the slope tests, and retain its off-band and turn targets.

Compare two students from the same checkpoint with equal updates, gap cost and speed reward. A imitates the screened combined wrapper. B keeps its wheel labels, relaxes rear-knee imitation on sprint rows, and charges physics-step occupancy with a per-motor budget of 33%. Compare 100 m times at equal achieved margin. Both actors hold position targets for 20 ms. PPO can change swing timing, but a cheaper PPO trajectory has yet to be demonstrated.

Reuse E1’s substep counters after checking parity with `rt_rules.py`. E1 reconstructs **requested** torque with a fixed braking law and counts positive requests at zero available torque. Score **applied** torque against the active signed limit, including launch and the evaluator’s zero-torque convention. Keep all 16 counters. Track overspeed separately. At W35, xr119 spends about 20% of dash substeps with at least one wheel above 35 rad/s.

**2. Late flexion buys a cheaper strict pass on two seeds.** In the X6 W34 physics logs, driving swing flexion at 11–12.2 rad/s contributes 27.2/27.5 points of rear-knee duty. Extension in that band contributes 2.2/2.2. The m30 hinge starts at 12.165 rad/s and misses most of those samples. Keep the hinge for folds and keep low-torque samples in the official score.

I tested an earlier return from flexion on xw90, with the wheel cap fixed at 0.90 above 29. Add `A × clip((-q-1.45)/0.20,0,1) × clip((-dq-8)/2,0,1)` radians to each rear-knee target, using observed signed joint angle (radians from joint zero) and velocity. This adds extension progressively during fast, late flexion. Each pair below is W34 seeds 1/2 at 0 ms with the measured curve and mirrored braking.

| Knee treatment | Worst knee duty (%) | 100 m (s) | Evaluator gap (mm) |
|---|---:|---:|---:|
| Wheel-only control | 36.1 / 36.1 | 17.56 / 17.52 | 290.8 / 289.6 |
| Earlier return +0.10 rad | 33.98 / 33.79 | 17.64 / 17.64 | 291.8 / 287.5 |
| Earlier return +0.15 rad | 33.28 / 33.33 | 17.70 / 17.78 | 280.9 / 283.2 |
| Earlier return +0.20 rad | 33.10 / 32.55 | 17.78 / 17.90 | 290.4 / 290.0 |
| xr119 | 33.2 / 34.8 | 17.72 / 17.66 | 284.9 / 289.2 |

All six new runs finished without self-contact. The +0.10 trim beat xr119’s time on both seeds and cleared 35% on every motor. None of the three trims cleared 33% on both seeds. Keep +0.10 as a timing baseline. Increasing amplitude alone has little support.

**3. Use a parent floor per W, lag and scenario.** W34 evaluator gaps on seeds 1/2 were 298.1/301.2 mm on X6 and 290.8/289.6 wheel-only. Knee-only at 11.9 gave 300.9/285.7. The wheel intervention narrowed both runs. The knee effect changes sign. At minimum gap the retracted front wheel coincides with the rear wheel under the body. Compare both axles’ fore–aft motion aligned to touchdown before assigning the change to deeper knee flexion.

Train a shortfall penalty on minimum same-side 3-D wheel-body distance, independent of teacher selection, including push and recovery. Set its onset above the corresponding measured m26 floor and tune by observed violations. Gate on the unrounded whole-run evaluator minimum at policy ticks. The physics-rate dash minimum from `gap_where.py` is a diagnostic. A generic 290 mm floor already undershoots W34 dash (291.2 mm). **At W28**, the 12-seed m26 dash floor is 372.7 mm (`zero5_m26f.json`), versus 282.5 mm on m30’s faster stride. Report the 90.2 mm deficit alongside W28 time. A lower W28 floor would change the lead’s rule.

**4. Keep C1 at 30 ms.** The front-left pairs in delayed replays establish a failure mode. The 12.5–17.9% training figure pools all ended episodes. Use m30d hits per exposed step and total hits at each lag. Its B4 and lag tables are separate marginals. Cross-tabulate current lag × drift and record the contact pair. If 30 ms dominates and costs 0–20 ms performance, test a smaller 30 ms sampling share with C1 still active. Report 30 ms separately as a delay stress test.

**Promotion.** Use 12 matched seeds per cell on the same evaluator build. Require completed W33–35 dashes with every motor ≤33% from command step to finish, zero own-pair contacts at 0/10/20 ms, and each cell’s minimum gap ≥m26. Report paired seed gaps as well. Compare dash, push, braking, W28 stride and tracking against m30 @6100. Among candidates clearing those gates, prefer lower any-wheel time above 35 rad/s. The ordinary zero5 battery lacks per-motor physics counters. Full xr119 rule evidence and later m30 checkpoint results were unavailable locally.

