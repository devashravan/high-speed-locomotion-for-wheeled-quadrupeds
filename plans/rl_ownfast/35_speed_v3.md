# 35: speed teacher V3 on r9tb @89, stage r12 (1 Dec 2026, ~20:40)

Owner (after plan 34 was held): keep r9tb @89; find another teacher with almost the same stability; no splaying at the
start on low friction; stance at zero command near the calibrated one; faster at BOTH commands 6.5 and 7 (+0.1 m/s held
is good); low-speed tracking not hindered; robustness may be traded at a safe limit; the gait should not change much.

## Probe round 5 (no hip offsets; rear-thigh lead + front stroke +10 %, wheel gate 34:38, gated by r9tb's own speed
## estimate, which reads 0.4-0.6 m/s low in the sprint; flip law, noise, 6 seeds)
| | r9tb @89 | V3 (lead 0.4, est. 5.5:6.2) | V4 (lead 0.35, 5.2:5.9) | V1 / V2 (lead 0.3, 5.0:5.7 / 5.2:5.9) |
|---|---|---|---|---|
| cmd 7: 100 m 15 / 20 ms | 16.59 / 16.68 | 16.31 / 16.34 | 16.28 / 16.33 | 16.27 / 16.36, 16.28 / 16.36 |
| cmd 7: held 15 / 20 | 6.54 / 6.48 | 6.71 / 6.67 | 6.72 / 6.69 | 6.72 / 6.66, 6.71 / 6.66 |
| cmd 6.5: 100 m 15 / 20 ms | 16.96 / 17.00 | 16.72 / 16.70 | 16.67 / 16.70 | 16.69 / 16.68, 16.70 / 16.71 |
| cmd 6.5: held 15 / 20 | 6.35 / 6.34 | 6.49 / 6.50 | 6.51 / 6.50 | 6.50 / 6.49 |
| flat dashes clean / min clearance | 24/24, 0.053 | 24/24, 0.050 | 24/24, 0.046 | 23/24 (30 ms contact), 0.018 / 0.048 |
| launch mu 0.2 / 0.4 / 1.0 (height / hip) | 0.390/12, 0.385/9, 0.396/13 | 0.390/12, 0.385/9, 0.397/13 | 0.389/12, 0.385/9, 0.396/13 | same |
| stance at 0: leg rms / creep | 0.013 / 0.463 | 0.013 / 0.463 | same | same |
| tracking 1-7 / low / reverse | 1.00 1.98 2.91 3.92 4.80 5.85 6.16 / +0.20 +0.53 -0.40 -0.50 / -0.29 -0.45 | identical up to 5 (6: 5.85, 7: 6.14) | 6: 5.93 | 6: 5.94-5.95 |
| obstacles, pushes | 12/18, 17/17 | 12/18, 17/17 | 12/18, 17/17 | 12/18, 17/17 |
| gain group | 3/5 (0 falls) | 3/5 (1 fall: lat40, report-only; r9tb self-collides there too) | 3/5 | 3/5 |
| turf wheel-wheel (32) | 21 | 21 | 21 | 17 / 19 |
The levers act only above command 5.5 (wrapper gates): stance and low-speed tracking are identical by construction and
by measurement. V3 = the best balance (+0.14 .. +0.19 m/s held at both commands, -0.24 .. -0.34 s over 100 m), at the
safe-limit clearance 0.050 (one seed 0.0499), no flat-dash contact.

## Claude proposal: r12 = r9tb's own recipe with teacher V3
r9t trainer (R9tBCPPO: r5 per-delay mid-speed teacher + r6 lateral teacher + the r4 sprint teacher), env = r9t's (no
field cohort), base = anchor = r9tb @89, teacher V3 (wrapper on r9tb) on clean straight rows with all six commands
>= 6.5 (XT_R4_CX 6.49), weight 3, 30-update blend, 90 updates. The same recipe copied ld30-on-r7t2 at ~95 % into r9sb.
Arm A (GPU 0) seed 42; arm B (GPU 3) seed 7 (replication, the result is near the clearance floor).
Early stop at 20 / 30: any flat-dash contact or fall, clearance < 0.048 at 15 / 20 ms (cmd 6.5 and 7), launch mu 0.2
< 0.385 m or > 15 deg.
Accept vs r9tb @89 (matched seeds): held +0.10 or more at commands 6.5 and 7 at 15 and 20 ms; 0 flat-dash contacts,
clearance >= 0.050; launch, stance (leg rms <= 0.015), tracking (+-0.03 m/s up to 5 m/s, low / reverse unchanged)
as r9tb; obstacles >= 11/18 and multi-seed obstacles / payload not worse than r9tb by more than 2 runs; pushes 17/17;
grass v2 wheel-contact runs <= 48 / 96 (r9tb 44) and 0 falls; mid rms <= r9tb + 0.005.
Questions: agree? Seed replication as arm B, or another lever / weight?

## Codex round 1 and the AGREED r12 (20:50)
V3, weight 3, both arms; arm B = seed 7 replication (a different lever / weight would blur the seed comparison; V4
is already below the floor). 0.048 m is an early-stop threshold only (updates 20 / 30: both commands at 15 / 20 ms,
contacts, falls, clearance, low-friction launch posture). Acceptance: zero flat-dash contacts at 0 / 15 / 20 / 30 ms;
the 0.050 m floor on UNROUNDED minima at both commands and both target delays (V3's 0.0499 seed is a real risk); +0.10
m/s held AND a shorter 100 m in every command / delay cell; stance by creep as well as leg rms; matched roll, ripple and
foot loads checked before promotion; the 40 ms fall reported separately as a stress diagnostic. Plus the trade limits
of the proposal (obstacles >= 11/18, multi-seed not worse by > 2, pushes 17/17, grass <= 48 / 96, mid rms).
Launch blocked until server disk space is freed (account quota full).

## r12 result (22:05): FAIL on speed, safe
Launched 21:38 (commit cb3cc4b) after freeing 5.6 GB of closed-probe timeseries. 100 m s / held m/s, flip, 6 seeds:
| | r9tb @89 | V3 (teacher) | r12a @89 (s42) | r12b @89 (s7) |
|---|---|---|---|---|
| cmd 7 @15 | 16.59 / 6.54 | 16.31 / 6.71 | 16.55 / 6.55 | 16.57 / 6.54 |
| cmd 7 @20 | 16.68 / 6.48 | 16.34 / 6.67 | 16.62 / 6.51 | 16.62 / 6.51 |
| cmd 6.5 @15 | 16.96 / 6.35 | 16.72 / 6.49 | 16.98 / 6.35 | 16.99 / 6.34 |
| cmd 6.5 @20 | 17.00 / 6.34 | 16.70 / 6.50 | 16.97 / 6.35 | 16.98 / 6.36 |
0 flat-dash contacts 0-30 ms, clearance >= 0.051 at 15 / 20 ms, 30 ms 0.044. Screens 20 / 30 OK (no early stop).
Cause, measured (teach_gate_probe.py, r9t env with noise, r12a @60, 39k R4 sprint rows): V3 differs from r9tb on only
34 % of the rows (true vx median 5.53; V3 active at vx ~6.26): its wheel gate 34:38 and estimator gate 5.5:6.2 are
closed while the robot accelerates, so 66 % of the labels equal the anchor. r9tb's teacher ld30 (command gate only)
was active on ~all rows, and r9tb was a second stage on it (base r9sb). Next: r13 plan with Codex.

## r13, agreed with Codex (rounds 2-3, 22:30)
Trainer rl/r13_bc.py (task Phase4-R13): R4 sprint rows weight 3 (XT_R9_W); rows where V3 changes the target (max |V3 -
anchor| > 0.01, unblended) 3 -> 9 over the 30-update blend; mid / lateral teachers unchanged; logs the active share
(newest command < / >= 6.75) and the student's rms error to V3 on active rows. Both gates of V3 kept. Anchor r9tb @89,
seed 42 both arms: r13a from r12a @89 (second stage on V3), r13b from r9tb @89. Chain scripts/rl_ownfast/r13_chain.sh.
New measurements: cmd 6.5 at 30 ms r9tb 17.18 s / 6.24 / clearance 0.0347, V3 17.22 / 6.30 / 0.0261; 0 ms (both
commands) V3 gives no gain (cmd 7 17.27 vs 17.23, cmd 6.5 17.37 vs 17.33; its gates stay mostly closed at 6.3 m/s).
Early stop at every screen (20 / 30 / 60 / 89): any flat-dash contact or fall; clearance < 0.048 at 15 / 20 ms; at 30 ms
< 0.040 (cmd 7) or < 0.030 (cmd 6.5); launch mu 0.2 < 0.385 m or > 15 deg.
Promotion: plan 35's rules (+0.10 held and a shorter 100 m in every cmd 6.5 / 7 x 15 / 20 ms cell, clearance >= 0.050
at 15 / 20, gait and robustness gates) plus 30 ms clearance >= 0.044 (cmd 7) / >= 0.033 (cmd 6.5) on unrounded minima,
and 0 ms: 0 contacts, mean 100 m <= 17.28 s (cmd 7) and <= 17.38 s (cmd 6.5), i.e. r9tb + 0.05 s.
Owner (22:40, after launch): 30 ms need not weigh much if 0 / 15 / 20 ms are good. So 30 ms is report-only: the early
stop no longer acts on 30 ms contacts or clearance (r9s_check XT_CHECK_30_HARD=0), and the 30 ms floors above are
reported, not promotion conditions. 0 / 15 / 20 ms rules unchanged.
