# 36: why command 6.5 does not improve; tracking at the top speeds (1 Dec 2026, 23:30)

Owner: find why 6.5 is not improving; move the mean / held speed toward the command (6.5) so the 100 m dash is as short
as possible at whatever command, with good tracking and the robustness kept; prioritise 0, 15 and 20 ms (30 ms is
report-only). Also: which checkpoint to continue (r9tb or later).

## Speed vs command (eval_critic/run_cmdsweep.py; 100 m dash, flip, training noise, 3 seeds; held m/s (held - cmd))
| delay | policy | 5.5 | 6.0 | 6.25 | 6.5 | 6.75 | 7.0 | 7.2 |
|---|---|---|---|---|---|---|---|---|
| 0 ms | r9tb @89 | 5.35 (-0.15) | 5.98 (-0.02) | 6.17 (-0.08) | 6.26 (-0.24) | 6.31 | 6.30 | 6.30 |
| 0 ms | V3 | 5.35 | 5.99 | 6.18 | 6.23 | 6.28 | 6.27 | 6.27 |
| 0 ms | r13a / r13b @89 | 5.36 | 5.94 / 5.93 | 6.14 / 6.16 | 6.25 | 6.27 / 6.29 | 6.27 / 6.28 | 6.27 / 6.29 |
| 15 ms | r9tb | 5.37 | 6.00 (-0.00) | 6.20 (-0.05) | 6.34 (-0.16) | 6.45 | 6.52 | 6.58 |
| 15 ms | V3 | 5.37 | 6.08 (+0.08) | 6.29 (+0.04) | 6.47 (-0.03) | 6.62 | 6.69 | 6.71 |
| 15 ms | r13a / r13b | 5.37 / 5.38 | 5.97 / 5.98 | 6.18 / 6.19 | 6.35 / 6.37 | 6.49 | 6.58 / 6.60 | 6.65 |
| 20 ms | r9tb | 5.38 | 5.99 (-0.01) | 6.20 (-0.05) | 6.33 (-0.17) | 6.42 | 6.47 | 6.52 |
| 20 ms | V3 | 5.39 | 6.13 (+0.13) | 6.33 (+0.08) | 6.49 (-0.01) | 6.61 | 6.67 | 6.69 |
| 20 ms | r13a / r13b | 5.37 / 5.39 | 5.96 / 5.98 | 6.18 / 6.21 | 6.36 / 6.37 | 6.48 | 6.58 / 6.57 | 6.63 / 6.64 |
- 0 ms: a hard ceiling 6.27 - 6.31 m/s from command 6.75 up, in every policy (V3 included: its estimator / wheel gates
  stay mostly closed at 0 ms). A higher command buys nothing.
- 15 / 20 ms: no ceiling, speed rises with the command, but under-tracks: -0.16 at 6.5, -0.5 at 7.
- Tracking is within 0.05 up to 6.0-6.25 at all delays; the 5.5 dash holds 5.35-5.39 (-0.12 .. -0.15).
- r13 moved only command >= 6.75 at 15 / 20 ms (+0.05 .. +0.11); nothing at 0 ms or at 6.5.

## Cause (measured, training side)
Every stage since r7t carries the r5 mid-speed teacher: r6a2 @70 at the per-delay command where r6a2 runs the requested
speed (scripts/rl_ownfast/cal_r6a2_70.json), rows with newest command in [2.75, 6.5), taper 0.25 (full to 6.25,
zero at 6.5), weight 3, sprint-set rows included. r6a2's table tops out at 6.28 / 6.39 / 6.33 m/s (cmd 7) at 0 / 15 /
20 ms; any request above that maps to r6a2 at its own maximum. r9tb's held at command 6.5 is 6.26 / 6.34 / 6.33 and its
0 ms ceiling is 6.30: the student copies r6a2's top speed on every row up to 6.5 and generalises it to 6.5. V3 (the
r12 / r13 sprint teacher) only labels rows with all six commands >= 6.49, and is active on ~1/3 of them.

## Which checkpoint (full gate, flip, + grass v2 + multi-seed)
| | r9tb @89 | r13a @89 | r13b @89 |
|---|---|---|---|
| 100 m cmd 7 @0/15/20 | 17.23 / 16.59 / 16.68 | 17.28 / 16.48 / 16.46 | 17.26 / 16.46 / 16.49 |
| obstacles (gate) | 12/18, 0 falls | 11/18, 3 falls (blocks10, mixed, step10) | 10/18, 4 falls |
| obstacles / payload multi-seed | 14/36 (1 fall) / 65/85 | 15/36 (3 falls) / 65/85 | 15/36 (0) / 68/85 |
| mid rms 0 / 15 / 20 ms | 0.111 / 0.063 / 0.047 | 0.089 / 0.059 / 0.048 | 0.088 / 0.053 / 0.047 |
| grass wheel-contact runs / 96 | 44 | 43 | 45 |
Launch, stance, pushes 17/17, low / lateral tracking unchanged. r13 gains only command 7 at 15 / 20 ms and adds
obstacle falls. Base for the next stage: r9tb @89.
