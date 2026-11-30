# 29: dash speed facts (1 Dec 2026, ~04:30), input for independent plans

Owner (1 Dec night): the priority now is the PEAK / mean speed at a forward command of 6.5 - 7 m/s, because the 100 m
dash time must come down. Compare with m13 @2980 (the other line's submission, own-fast branch). No abrupt changes;
the gait must not degrade; hardware delay 15 - 20 ms is the target (0 and 30 ms reported). Server GPUs 0 and 3 free
overnight (GPU 1 idle, GPU 2 another user's). Measure first.

## Evaluator
eval_critic/run_gate.py: flipped braking law, measured leg curve, sensor noise. Dash = command 7 straight, 100 m;
command is a STEP at ~1.0 s after a standing settle; the 100 m timer starts at the step. 6 seeds per delay.

## r7t2 @70 (our candidate) vs m13 @2980, same evaluator, flip law, mean of 6 seeds
| | delay | t100 s | peak | held | t->5 | t->6 | split 25 m s | min clearance m | contacts |
|---|---|---|---|---|---|---|---|---|---|
| r7t2 | 0 | 17.23 | 6.42 | 6.31 | 3.30 | 5.07 | 5.35 | 0.053 | 0 |
| r7t2 | 15 | 16.84 | 6.51 | 6.42 | 2.96 | 4.03 | 5.16 | 0.056 | 0 |
| r7t2 | 20 | 16.94 | 6.44 | 6.36 | 2.90 | 3.90 | 5.14 | 0.056 | 0 |
| r7t2 | 30 | 17.07 | 6.39 | 6.28 | 2.88 | 3.95 | 5.16 | 0.048 | 0 |
| m13 | 0 | 17.42 | 6.43 | 6.31 | 3.64 | 5.62 | 5.54 | 0.055 | 0 |
| m13 | 15 | 17.21 | 6.44 | 6.35 | 3.44 | 4.64 | 5.38 | 0.053 | 0 |
| m13 | 20 | 17.40 | 6.34 | 6.26 | 3.40 | 4.73 | 5.40 | 0.053 | 0 |
| m13 | 30 | 19.04 ±0.5 | 6.14 | 5.98 | 3.43 | 5.08 | 5.49 | 0.015 | 0 |
(times t->5 / t->6 are absolute sim times; the step is at ~1.0 s.) r7t2 is faster than m13 at every delay; m13 has a
deliberately soft "calm start" (seen command limited until the wheels are fast) and a launch boost on top of it.
Full gate of m13 (tracking, slopes, lateral, pushes, payload, obstacles) is running.

Time budget of r7t2 at 15 ms: an instant 6.42 m/s would give 15.6 s; actual 16.84, so ~1.25 s is lost in the
launch (0 -> 90 % in 3.96 s / 17.4 m). +0.1 m/s held top speed is worth ~0.24 s.

## Sprint state of r7t2 (dash, t > 6 s, 18 runs at 0/15/20 ms)
- Wheel action mean 8.34 (target 41.7 rad/s of the 45 clip), std 0.12: the wheel target is pinned near the top.
  Wheel speed peak 42-43 rad/s; rim speed 3.1-3.3 m/s, so roughly half the 6.4 m/s comes from leg sweep.
- Each wheel is off the ground ~79 % of the time (bounding / trot-gallop), leg_sat_frac 0.9 (some leg joint at its
  torque-speed limit 90 % of the time). Leg and wheel motors are both near their limits in the sprint.
- Sprint action means (policy order hip thigh calf wheel x FL FR RL RR): thigh F 1.00, R 0.92; calf F -0.28, R 0.03.
- Launch, first 2 s after the step: wheel-limit saturation only ~9 % of the time (the launch is soft by choice).

## Levers known from the m13 line (own-fast CHANGES.md, their evaluator)
- lboost (wheel target +4 rad/s while mean wheel speed < 20-32 at command > 5): -0.27 s / 100 m on their line.
- stride gain agrt = 0.10 (rear thigh swings 10 % more about its sprint mean): +0.09 m/s.
- rear-thigh phase lead ld = 0.2: part of m5 (+0.17 m/s over m3).
- Distillation of such teacher rules into the network copies ~0.6 - 0.9 of the effect (needs long runs, m12 310 updates).
- Commands above 7 make policies slower (8 -> 6.09, 9 -> 5.85 on s3d).
No-training probes of these on r7t2 @70 are running now (lb44, lb22, ag10, ld20, lb44+ag10; dash, launch, gain groups).

## Our method and what it taught
- PPO + BC (lambda 100) to a frozen anchor; hip hold off (re-learning the hold raised the hip gain, the r6a3/r6b/r7t
  margin loss). Stages are 90 updates from the anchor; a teacher (wrapper) on selected rows is the reliable way to
  move behaviour; pure reward changes under this BC barely move it.
- r8l (just finished, slopes): two arms, 90 updates, ascent progress reward x2 + descent tracking + lower leg BC on
  slope rows: no climb gain (-2 .. +4 %), descent error unchanged (0.8 - 1.0 m/s on 10.5 m ramps). Training climb slip
  ~41 %, climb speed 1.6 - 1.7 m/s on a 3 - 5 m/s command. Under the anchor, reward-only changes did not move the policy.

## m13 known issues (own-fast CHANGES.md)
Peak inside 5 s no better than s3d; 15 deg slope and 10 kg payload slower than s3d; 30 ms delay degrades (our
evaluator: 19.0 s, clearance 0.015 m); rear-knee torque share 52.5 %, wheel peak 41 rad/s; sideways only at low forward
command; obstacles 10 cm blocks 13-14 of 18.
