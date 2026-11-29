# rl_ownfast r2a2: agreed retry (Claude + Codex, 30 Nov 2026, 01:40)

Record: 09 (Claude's draft after r2a's null result) and Codex's review (summarised here).

## Agreed diagnosis
r2a's releases were reachable (stance gate engages on standing rows; low-speed rows exist), but the exposure was
1-2.5 % of samples and the releases bottomed at weight 0.1 (still an effective BC coefficient of 10 against
lambda 100): too little to move a shared actor. Two small bugs found by Codex, fixed in r2a2:
- the per-row feature is computed before the command resample of the same step, so on a command change the stored
  row pairs the old feature with the new command; reset rows got "clean, fully standing" metadata. Fix: reset rows
  get "unknown" (no release, no stance label); the stance timer is prefilled only when an episode starts at zero.
- (logging) eligible fractions / applied per-output weights / student-to-teacher movement per class are logged.

## Changes (from r1b @89, which stays the BC anchor and the warm start)
1. Low-speed teacher (repo method W2A, "tracks within 5 %", plans/teacher_student_approaches.md): r1b @89 fed a
   calibrated forward command, each history frame's own command mapped through the inverse of r1b's measured curve
   (analysis/calib_r1b; e.g. desired 0.25 -> internal ~0.50, 0.5 -> ~0.70, 1.0 -> ~1.18, 1.5 -> ~1.62); zero, sign
   changes and commands outside 0.2 <= |c| <= 2.0 pass through; reverse internal command clipped at the trained -1.0
   (so about -0.41 is the most reverse can give). The student's observation and rewards keep the requested command.
   Labels on all 16 outputs, weight 1, blended in over 30 actor updates, only on settled straight rows on FLAT,
   UNLOADED tiles (rough / loaded rows keep r1b's labels until a later screen shows the teacher is safe there).
   Correction tapered to zero at the band edges (0.2 and 2.0 m/s).
2. Stance teacher = bounded measured-pose correction, not action 0: on stance rows of flat unloaded episodes, leg
   label = r1b's action + clip((q_default - q_measured) / action_scale, +-0.15 rad / action_scale), wheel label 0.
   Rationale: with PD control a measured angle needs a target offset of about tau / Kp; correcting by the measured
   error converges to the target that holds the calibrated angle (the r1 @50 action-0 label did not). Loaded / rough
   stance rows keep r1b's labels. Loaded standing roll screened early.
3. Exposure: 20 % of flat, unloaded resets outside dash / sprint / exam cohorts become stance-creep episodes,
   ~12 s: half "zero 3 s -> forward 4 s -> zero 5 s", half "zero 3 s -> reverse 4 s -> zero 5 s"; forward speed drawn
   from {0.25, 0.5, 1.0, 1.5} and U(0.2, 2.0), reverse from {-0.25, -0.5} and U(-0.5, -0.2); 1 in 5 is a zero-only hold.
4. r2a's stance / tracking rewards stay (they agree with the labels).
Budget 10 critic + 80 actor updates; screens at 40 / 60 / 80 actor updates on the server.

## Pass
Stance leg rms (12 leg joints, mean over the last 20 s of a 30 s stand) <= 0.05 rad; 30 s path <= 0.20 m and net drift
<= 0.10 m; loaded corner standing roll at the end of the 1 s settle not above r1b's (5-8 deg); speed within 0.1 m/s at
0.25 / 0.5 / 1.0 / 1.5, reverse at least -0.35 at command -0.5; no regression vs r1b on delayed dashes, obstacles,
pushes and payload turns.

## Disputed / open
- A matched exposure-only control would attribute the gain to quota vs teacher; not run unless the owner wants it.
- Reverse -1.0 m/s stays out of reach without new learning beyond the trained command range.

## Owner decision and implementation (30 Nov, 01:50)
Owner asked whether the teacher hard-codes commands; answer: the calibrated command exists only to compute training
targets, the student always observes the real command, nothing is exported. Owner chose the COMBINED version:
teacher labels on flat, unloaded, settled straight low-speed rows; on other low-speed rows (rough / payload) the wheel
hold is released completely (weight 0) so the tracking reward drives them.
Code: `rl/r2a2_bc.py` (R2A2BCPPO: teacher, stance correction), `phase4_r2a2_env_cfg.py` (task
`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R2a2`, stance-creep quota), `scripts/rl_ownfast/r2a2_train.sh`,
`tests/test_r2a2_runtime.py`. Teacher command map (desired -> teacher-side): 0.2 -> 0.44, 0.25 -> 0.49, 0.5 -> 0.68,
1.0 -> 1.19, 1.5 -> 1.64, 1.9 -> 1.98; reverse -0.2 -> -0.59, -0.25 -> -0.69, -0.5 -> -1.0 (clipped); taper
0.15-0.2 m/s and 1.9-2.0 m/s.
