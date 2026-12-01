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

## Lever probes on r9tb (pwrap_of, command gate 5.5:6.5 only; held m/s at cmd 6.5 / 7; 3-6 seeds)
| | 0 ms | 15 ms | 20 ms |
|---|---|---|---|
| r9tb | 6.26 / 6.30 | 6.34 / 6.52 | 6.33 / 6.47 |
| z4 rear-thigh lead 0.6 | 6.16 / 6.15 (worse) | 6.56 / 6.74 | 6.53 / 6.68 |
| z1 V3 levers ungated | 6.22 / 6.25 | 6.50 / 6.71 | 6.49 / 6.68 |
| z3 front stroke 0.15 | 6.33 / 6.40 | 6.36 / 6.58 | 6.33 / 6.52 (clr 0.039) |
| z7 front stroke 0.15 + rear stroke 0.10 | 6.44 / 6.50 (100 m 16.89 / 16.75) | (running) | (running) |
Levers are delay-dependent: rear lead helps 15 / 20 ms and hurts 0 ms; stroke (front + rear) lifts the 0 ms ceiling.

## Claude proposal r14 and Codex round 1 (agreed direction, 23:55)
Base = anchor = r9tb @89 (r13 adds obstacle falls; its gains are only cmd >= 6.75 at 15 / 20 ms).
Codex: per-delay teacher (not one compromise); r5 band ends at 6.0 (taper 0.25); blend anchor -> top-speed targets over
commands 6.0 - 6.5 on clean, flat, unloaded, straight, settled rows; masks disjoint, active rows logged by command and
delay; weight 3, 30-update blend, <= 90 updates; GPU 0 labels at the requested command, GPU 3 same wrappers with a
per-delay command calibration (monotonic segments only, capped +-0.15 m/s; if calibration fails the probes, GPU 3 =
GPU 0 with seed 7); weight-3 anchor on obstacle / loaded-stop rows; env and observations unchanged; 30 ms rows = anchor;
10 ms probed separately before assigning a teacher. Teacher selection per delay: shortest 100 m among variants that
improve 6.5 tracking, clear 0.050 m with zero flat contacts, keep mu 0.2 launch >= 0.385 m / <= 15 deg and add no
obstacle falls (launch kept as the anchor through a smooth settled-speed gate).
Screens 20 / 30: stop on new flat contacts / falls, clearance < 0.048 at 6.5 or 7, launch breach, a reproducible new
obstacle fall; recheck 60 / 89. Accept: 6.5 held within 0.10 of the command at 0 / 15 / 20 ms; 0 flat contacts and
clearance >= 0.050; >= 0.10 s off r9tb's 100 m at each delay on the same command grid; obstacles >= 12/18 with zero
gate falls, multi-seed obstacles and payload no worse; pushes 17/17; grass <= 44/96; gait, stance, low-speed tracking
as r9tb; 30 ms reported.

## r14 teacher selection and Codex round 2 (2 Dec, 00:50)
Probes at 0 / 10 / 15 / 20 ms (6 seeds, cmd 6.5 / 7 held, min clearance): 0 ms z13 (front stroke 0.15 + rear stroke
0.20) 6.51 / 6.58, 0.050, launch OK, obstacles 11/18 0 falls; 10 / 15 / 20 ms V3 6.50 / 6.62, 6.47 / 6.69, 6.49 / 6.67,
0.051 / 0.050 / 0.0495; z13 has a contact at 20 ms, V3 is slower than r9tb at 0 ms -> per-delay teacher. Rejected: z7
(launch 0.366 m / 18 deg, 3 obstacle falls), z12 (2 obstacle falls), z10 / z11 (clearance 0.009-0.020 at 15 / 20), z4.
Calibration scripts/rl_ownfast/cal_r14_top.json (teachers overshoot +0.05..+0.13 at 6.0-6.25, on command at 6.5).
Codex round 2: launch both arms as guarded pilots (z13 misses obstacles 12/18 by one case, V3 the 0.050 floor by
0.5 mm); final bars unchanged. Early stop at every screen: 0.048 floor at 0 / 15 / 20 ms on both commands, any flat
contact / fall, launch breach, any new obstacle fall vs r9tb (stricter reading of "one reproducible"). Promote only
with unrounded clearance >= 0.050, obstacles >= 12/18 with zero gate falls, and the agreed tracking / dash / gait /
robustness results.

## r14 result and Codex round 3 (2 Dec, 00:30)
r14a (uncalibrated) stopped @20, r14b (calibrated) stopped @30 on new gate obstacle falls (r14a blocks10_s1, mixed_s0;
r14b step10_s0, mixed_s0). Case-level recheck (eval_critic/obst_recheck.py, seeds 3-8): mixed reproduces in both
(1 / 6 vs r9tb 0 / 6), blocks10 / step10 do not. Speed was moving: r14b @30 (flip, 6 seeds, 100 m / held) cmd 7 @0 ms
16.96 / 6.40 (r9tb 17.23 / 6.30), cmd 6.5 @0 ms 17.13 / 6.34 (17.33 / 6.26), cmd 6.5 @15 / 20 16.89 / 16.91, held
6.39 / 6.38 (16.96 / 17.00, 6.35 / 6.34), cmd 7 @15 / 20 16.47 / 16.55; no dash contacts, clearance >= 0.0499.
Cause on the training side: Codex's round-1 item "weight-3 anchor on obstacle and loaded-stop rows" was not
implemented; obstacle rows with a moving command had thigh / knee BC x 0.35 (XT_R1_RELAX).
Codex round 3: relaunch both arms from r9tb @89 with the anchor label at weight 3 on all 16 outputs of obstacle rows
and loaded stop rows, applied after every other teacher / relax (XT_R14_HOLD_W, rl/r14_bc.py, tested); keep a
case-level veto: a new gate obstacle fall stops an arm if that obstacle falls more often than r9tb on seeds 3-8
(obst_recheck.py, run at every screen); dash and launch gates unchanged. Arms r14c (uncalibrated) / r14d (calibrated).

## r14c / r14d result and owner decision (2 Dec, 01:10)
r14c (uncalibrated) stopped @60 (step10 recheck 2 vs 1); r14d (calibrated) ran to 89, screens all OK.
| flip | r9tb @89 | r14d @89 | r14c @60 |
|---|---|---|---|
| 100 m cmd 7 @0/15/20 | 17.23 / 16.59 / 16.68 | 16.86 / 16.36 / 16.43 | 16.92 / 16.41 / 16.48 |
| 100 m cmd 6.5 @0/15/20 | 17.33 / 16.96 / 17.00 | 17.05 / 16.82 / 16.84 | 17.09 / 16.84 / 16.84 |
| held at 6.5 @0/15/20 | 6.26 / 6.35 / 6.34 | 6.37 / 6.43 / 6.42 | 6.35 / 6.42 / 6.41 |
| obstacles gate / multi-seed | 12/18 0 falls / 14/36 1 | 11/18 0 / 15/36 1 | 9/18 2 / 15/36 2 |
| slopes / grass w-w runs | 20/21 / 44 | 20/21 / 45 | 18/21 / 40 |
| 40 ms stress (report) | 0 falls | 1 | 2 |
Pushes 17/17, launch, stance, low / reverse / lateral, payload 65/85 identical for all three. r14d misses vs our bars:
6.5 @0 ms held -0.13 (bar 0.10), 0 ms cmd 7 clearance 0.0486, gate obstacles 11/18, grass 45. Codex: hold r9tb, check
r14c @60. Owner: accept r14d if it matches robustness and r14c is not better -> r14d @89 is the candidate
(runs/rl_ownfast_r14d_89, local). Local sim2sim (flip, 12 s from rest, scene_flat): mean vx cmd 6.5 / 7 r9tb 5.53 /
5.57, r14d 5.62 / 5.68; min clearance 0.053 / 0.051 both.
