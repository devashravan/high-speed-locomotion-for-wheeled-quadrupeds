# rl_ownfast iteration 2, retry: r2a2 (Claude's draft, 30 Nov 2026, 01:20)

## r2a result: no change (flipped-law gate, same cases)
| | r1b @89 | r2a @50 | r2a @70 | r2a @89 |
|---|---|---|---|---|
| stance leg rms from calibrated (rad) | 0.155 | 0.158 | 0.157 | 0.155 |
| standing net drift / path, 30 s (m) | 0.002 / 0.495 | 0.011 / 0.476 | 0.004 / 0.475 | 0.006 / 0.481 |
| vx at command 0.25 / 0.5 / -0.5 / -1 | 0.04 / 0.25 / -0.16 / -0.41 | 0.05 / 0.28 / -0.16 / -0.42 | 0.04 / 0.28 / -0.15 / -0.41 | 0.05 / 0.29 / -0.15 / -0.42 |
| everything else | equal within noise (dash, Kp, obstacles 9-10/18, pushes 17/17, payload 8-9/17) |
Training read-outs: after 40 actor updates the stance leg outputs moved 0.007 action units from r1b and the low-speed
wheel outputs 0.026; low-speed relative error flat at 0.37. Exposure: stance rows with the legs released 1-2.5 % of
the samples, low-speed rows with the wheels released ~1 %. The rewards cannot move a shared network against a
lambda-100 hold on the other 97 % of rows with that little exposure (consistent with the repo's teacher notes:
"reward penalties ... kept failing ... A teacher gives an exact target", plans/teacher_student_approaches.md).

## Measured calibration of r1b @89 (flat, flipped law, noise; steady mean after 6 s)
command -> speed: 0.3 -> 0.08, 0.4 -> 0.15, 0.5 -> 0.26, 0.6 -> 0.41, 0.75 -> 0.58, 0.9 -> 0.73, 1.0 -> 0.83,
1.25 -> 1.05, 1.5 -> 1.32, 1.75 -> 1.64, 2.0 -> 1.92, 2.5 -> 2.39; reverse -0.25 -> -0.03, -0.5 -> -0.15,
-0.75 -> -0.28, -1.0 -> -0.41, -1.25 -> -0.52, -1.5 -> -0.61, -2.0 -> -0.77. Repeatable (std 0.01-0.04 m/s).

## Proposal r2a2 (from r1b @89; teacher labels instead of rewards; more exposure)
1. Low-speed teacher (repo method W2A, "tracks within 5 %", teacher_student_approaches.md; tool
   scripts/collab_tools/cal_wrap.py): T_low = r1b @89 fed f^-1(c) on every history frame's forward command, f^-1 the
   inverse of the table above for 0.2 <= c <= 2.0 (forward) and -0.5 <= c <= -0.2 (reverse, inside the trained
   command range: -0.5 needs an internal -1.2... no: internal command clipped at -1.0 (trained limit), so reverse is
   only partly fixable; target -0.5 -> internal -1.0 gives -0.41). Labels (all 16 outputs) on straight rows with
   0.2 <= |c| <= 2.0 on ALL terrains / loads (the teacher only reads the observation, so no conflicting labels),
   weight 1, ramped in over 30 updates; outside the band the teacher equals r1b exactly.
2. Stance teacher: on stance rows (r2 gate) of FLAT, UNLOADED episodes, leg labels = 0 (calibrated stance), wheel
   labels = 0, weight 1. Loaded / rough stance rows keep r1b's leg labels at weight 1 (the r1 @50 failure came from
   applying action 0 to loaded rows). Screen loaded standing roll explicitly.
3. Exposure: 20 % of flat, unloaded, non-dash resets become "stance-creep" episodes: zero 3-5 s -> creep U(0.2, 1.5)
   4-6 s -> zero 3-5 s -> reverse U(-0.5, -0.2) 4-6 s -> zero (same stage-machine pattern as r1's paired manoeuvres).
4. Keep r2a's stance / tracking rewards (they agree with the labels) and everything from r1b.
Budget 10 critic + 80 actor updates, screens at 40 / 60 / 80 actor updates on the server.
Pass: stance leg rms <= 0.05 rad unloaded and loaded corner standing roll <= 7 deg; vx within 0.1 m/s at 0.25 / 0.5 /
1.0 / 1.5 (forward), reverse at least -0.35 at command -0.5; nothing else worse than r1b.
