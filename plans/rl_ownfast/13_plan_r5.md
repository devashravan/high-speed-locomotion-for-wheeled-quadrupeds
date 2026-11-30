# rl_ownfast stage r5 (30 Nov 2026, 16:30): mid-speed tracking (r5t), peak-speed probe, lateral and slope requests

Base and BC anchor from here: r4s @89 (owner: 30 ms is the worst case, @89 passes more scenarios than @50).

## 1. Mid-speed tracking: measured cause
r4s @89, flat, flipped law, noise, steady speed after 6 s (scripts/rl_ownfast/calib_speed.sh + fit_cal.py -> scripts/rl_ownfast/cal_r4s89.json):
| cmd | 0 ms | 10 ms | 15 ms | 20 ms | 30 ms |
|---|---|---|---|---|---|
| 2.5 | 2.39 | 2.39 | 2.39 | 2.39 | 2.38 |
| 3.0 | 2.74 | 2.74 | 2.74 | 2.74 | 2.74 |
| 3.5 | 2.95 | 2.97 | 3.01 | 3.08 | 3.13 |
| 4.0 | 3.37 | 3.53 | 3.64 | 3.72 | 3.95 |
| 4.5 | 4.07 | 4.27 | 4.41 | 4.59 | 4.90 |
| 5.0 | 4.78 | 5.05 | 5.24 | 5.42 | 5.63 |
| 5.5 | 5.43 | 5.83 | 5.97 | 6.06 | 6.04 |
| 6.0 | 5.95 | 6.13 | 6.22 | 6.21 | 6.10 |
- A steady bias, not ripple (speed std 0.01 - 0.05 m/s). p2 and r3a give the same speeds at 0 ms (within 0.04 m/s):
  every stage held this band to its parent by BC, so nothing corrected it.
- From a 3.5 command the wheel target is pinned near 3.4 m/s rim speed (40 rad/s); the legs have to add the rest.
- The speed for one command rises with the delay, so one command map cannot fit all delays.
- Every curve is strictly rising: the base can run every speed in 2 - 6 m/s, at some other command.

## 2. r5t: teacher = the base at the command that gives the requested speed, per delay
The method of r2a2's low-speed teacher (0.5 command: 0.24 -> 0.47 m/s), which is a training target only:
- rows: flat, unloaded, straight, six equal command frames, not a moving stop, 2.0 < cmd < 6.0, delay known;
- label: base jit on a copy of the observation with the forward command of all six frames replaced by the inverse of
  the table of THIS env's delay (the env passes the episode delay as extras["r5_lag"]; the actor never sees it);
  correction tapered to zero over 0.25 m/s at 2.0 and 6.0; weight 1 on 16 outputs, 30-update blend;
- everything else as r4s's parent stage r3 (same env, rewards, command mix, delays 0/10/15/20/30 ms at
  0.1/0.15/0.25/0.3/0.2, lr 2e-5, 90 updates, 4096 envs). No sprint teacher: the anchor already has the fold.
- Files: rl/r5_bc.py (R5BCPPO on R3BCPPO), config/dhav1w/phase4_r5_env_cfg.py, task ...-Phase4-R5t,
  scripts/rl_ownfast/r5t_train.sh, tests/test_r5_runtime.py, gate group "mid" (7 commands x 4 delays).
- Risk: the student sees no delay. If it cannot tell the delay from its history it learns the delay-averaged label:
  the bias is then removed only on average and a spread of about +-0.25 m/s between 0 and 30 ms remains at 4 - 5 m/s.
  Fallback then: a short second pass with reduced wheel weight on these rows so the tracking reward closes the rest.
- Accept: mid rms error (2.5 - 5.5, 0/15/20 ms) clearly below the base's; dash held / t100, stance, low speed,
  pushes, obstacles not below r4s @89; no leg contacts.

## 3. Peak speed: probe of deeper folds on r4s @89 (no training, dash 6 seeds per delay, flipped law)
| teacher on r4s @89 | held 0 | t100 0 | held 15 | held 20 | held 30 |
|---|---|---|---|---|---|
| r4s @89 itself | 6.139 | 17.63 | 6.320 | 6.279 | 6.197 |
| +fold 0.08, rear knee +0.01 | 6.143 | 17.62 | 6.365 | 6.358 | 6.246 |
| +fold 0.08, rear knee +0.02 | 6.159 | 17.56 | 6.360 | 6.330 | 6.228 |
| +fold 0.12, rear knee +0.02 | 6.120 | 17.66 | 6.374 | 6.373 | 6.257 |
| +fold 0.15, rear knee +0.02 | 6.070 | 17.77 | 6.390 | 6.400 | 6.250 |
At 0 ms the fold is used up: best +0.02 m/s (a student copies about 60 % of a teacher), and deeper folds are slower.
At 15 - 20 ms +0.04 to +0.12. The base's own curve saturates too (cmd 6.5 -> 6.12, cmd 7 -> 6.14 at 0 ms).
Conclusion: this teacher family cannot raise the 0 ms peak further; not worth a GPU. A 0 ms gain needs a new lever.

## 4. Owner requests of 30 Nov 16:20, measured on r4s @89 first
- Lateral command +-1 m/s: commanded 0.5 -> 0.12 m/s, 1.0 -> 0.48, -1.0 -> -0.47, (vx 2, vy 1) -> vy 0.34.
  The env samples lin_vel_y in +-0.5. Lateral is weak already inside the trained range.
- Slopes: the training env has NO slope column (obstacles 0.29, flat 0.36, random_rough 0.31, a15_uneven 0.04).
  r4s @89 at a 2 m/s command over 2 m ramps up and down: 15 / 20 / 25 / 30 deg all completed, no fall, mean speed
  1.76 / 1.64 / 1.47 / 1.21 m/s.
- Why lateral is weak: the D2 command draw (phase4_arm21s_env_cfg.py, `vel_command_b[ids, 1] = 0.0`) zeroes the
  lateral command on every D row, and XT_D2_FRAC = 1.0 on flat (0.25 on rough): recent stages hardly ever commanded
  lateral motion, and BC holds the rest to the parent. No policy of this lineage is a lateral teacher.

## 5. Proposal for the two requests (r6, after r5t; to be reviewed)
- r6y lateral: a seventh command kind on flat, unloaded rows: vy U(0.2, 1.0) with random sign, vx in {0, U(0, 2)},
  wz 0; on these rows hip / thigh / knee BC weight released (as r1's manoeuvre rows) and a lateral tracking reward
  of the same shape as r2_track_low; range in deploy.yaml raised to +-1 only if the gate shows it is tracked.
  Open: no teacher, so this is reward-driven; r2a showed reward-only releases can be too weak. Needs a probe run.
- r6s slopes: a pyramid slope column (mjlab HfPyramidSlopedTerrainCfg, 20 -> 30 deg over the rows, 15 % of envs,
  taken proportionally from the other columns), commands capped on it like the rough columns. Open before coding:
  42 places use the tile column index (flat_col, obstacle columns), base-height terms measure world z (CLAUDE.md
  trap), and wheel friction is randomised down to 0.04 while a 25 deg slope needs mu > 0.47.
  The base already passes 15 - 30 deg ramps at 2 m/s, so first extend the gate (speeds 1 / 3.5, 10 kg, low mu,
  descent braking) to see what actually fails.

## 6. Codex review (30 Nov 17:00) and what changed
- Bug (fixed): teacher rows at 5.5 <= cmd < 6.0 overwrote the sprint set's thigh / knee release and labels. Band is now
  2.0 - 5.5 and rows of the sprint set are excluded; below 5.5 r1's band rows already carry weight 1, so r5t changes
  only their labels. Stale `r5_mid_label_shift` logging fixed.
- Checked correct: delay carry-over into storage rows incl. resets (first row of a new episode = unknown, no label),
  term order after r1_feat, minibatch key shapes.
- Method: with the delay not observable the student learns the mean ACTION over delays, not a guaranteed mean speed.
  Asked for a no-training benchmark of one delay-independent map first -> done (scripts/rl_ownfast/cmdmap_wrap.py,
  inverse commands averaged with the training delay weights, rolled out on the base; steady error per command
  2.5 / 3 / 3.5 / 4 / 4.5 / 5 / 5.5, m/s):
  | delay | base | one map |
  |---|---|---|
  | 0 ms | -0.11 -0.25 -0.55 -0.63 -0.43 -0.21 -0.07 | +0.00 -0.06 -0.25 -0.33 -0.42 -0.51 -0.07 |
  | 15 ms | -0.11 -0.26 -0.49 -0.36 -0.09 +0.24 +0.47 | +0.00 -0.02 -0.04 -0.05 -0.07 -0.08 +0.47 |
  | 20 ms | -0.11 -0.26 -0.42 -0.28 +0.09 +0.42 +0.56 | +0.00 +0.01 +0.07 +0.08 +0.10 +0.12 +0.56 |
  | 30 ms | -0.12 -0.26 -0.37 -0.05 +0.39 +0.63 +0.54 | -0.00 +0.10 +0.22 +0.36 +0.41 +0.38 +0.54 |
  So the floor of r5t (student cannot tell the delay) is: within 0.12 m/s for 2.5 - 5.0 at the 15 - 20 ms expected on
  the hardware, about half the bias left at 0 ms above 3.5 and an overspeed of 0.2 - 0.4 at 30 ms. The per-delay
  labels can only improve on that. The 5.5 command (sprint set, untouched) keeps its overspeed under delay.
- Calibration is single-seed: enough to place the bias (the probe above reproduced it), not a promotion gate; the
  screen uses the "mid" gate group on the trained checkpoints.
- Peak: agreed, stop sweeping folds. Lead to test next: other sprint gaits of the repo (tqwa donor, m1: ~6.5 peak
  under plateau braking, with robustness costs) re-screened under the flipped law before use as teachers.
- Lateral: a dedicated lateral cohort (D2's mix asserts six kinds; kind 7 = zero-command stop), leg release plus an
  explicit vy reward. Slopes: friction floor in this chain is 0.25 (not 0.04); base_height already uses clearance;
  append the column after Arm15 builds the grid and update sub_terrains / num_cols / dash_terrains /
  dash_frac_by_terrain together; gate sustained ascent, descent braking and restart first.
