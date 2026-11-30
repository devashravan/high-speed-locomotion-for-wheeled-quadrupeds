# Code review brief for Codex: r6a (read-only; no edits, no training, no fetch, no remote)

Repo /home/shravan/hsl-rl-ownfast, branch rl_ownfast, uncommitted files (see `git status`, `git diff`). Agreed plan:
plans/rl_ownfast/17_agreed_plan_r6.md (run 1). Base and BC anchor: r5t @70.
Files: xterra_loco/mjlab/rl/r6_bc.py (R6BCPPO on R3BCPPO),
xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_r6_env_cfg.py (lateral cohort),
scripts/rl_ownfast/r6a_train.sh, scripts/rl_ownfast/latcal_r5t70.json, tests/test_r6_runtime.py,
task registration at the end of config/dhav1w/__init__.py.

Facts measured since the plan:
- Hip-hold wrapper on r5t @70 (k 2, band 0.10, cap 0.15), worst case over launches at 0 / 20 ms, cmd 4, relaunch:
  friction 0.2: 0.327 m / 33 deg -> 0.376 / 17; 0.4: 0.359 / 21 -> 0.378 / 12; 1.0: 0.397 / 14 -> 0.397 / 10.
  Dash (6 seeds x 4 delays) held 6.21 / 6.34 / 6.29 / 6.21 -> 6.20 / 6.35 / 6.30 / 6.23, t100 within 0.02 s;
  obstacles 8/18 -> 9/18; pushes 17/17; no dash contacts.
- Lateral table (r5t @70; mean of 0 and 20 ms): see the json. Delay matters (cmd 1.0 at vx 0: 0.51 at 0 ms, 0.61 at
  20 ms); the table uses the mean and no per-delay split.
- Eligible rows: with the launcher settings only 1.5 % of rows are ordinary flat unloaded rows (flat 36 %: dash 17.8,
  exam 10.8, payload 9.7, sprint cohort 6.9), so XT_R6_LAT_P = 0.5 gives about 0.75 % lateral rows (r2a2's low-speed
  teacher set was 0.95 % of rows and moved 0.5 m/s tracking from 0.24 to 0.47).

Please check, with file:line:
1. r6_bc.py: row masks (lateral: clean, settled in cx and cy, no turn, not stop, 0.05 < |cy| <= 0.55, -0.05 <= cx
   <= 2.2; hip hold: straight in all six frames, not sets["stand"], not r2_stance, not r1_stop), index arithmetic for
   the command frames and the newest joint_pos frame, hip index order, weights (W[lat] = 1 on 16 outputs; hip weight
   raised to at least 1 on active rows), interaction with the parents' row classes (r1 band, D2 "rest" 0.01, r2a2
   low teacher whose band is |cx| 0.15 - 2.0 with |cy| < 0.05, r3 stance label, sprint set), and that the hip
   correction is added to a label that is never the student's own output EXCEPT on r3 stance rows (excluded here).
   Is hip hold on rough / loaded / obstacle straight rows acceptable (wrapped-base obstacles 9/18 vs 8/18)?
2. lat_command: correctness of the inverse and the vx interpolation; behaviour for requests below the first table
   speed and above the last; sign handling.
3. phase4_r6_env_cfg.py: is calling _r1_set(pick, vx, 0, hold, 0) then writing vy, vel_command_w and _d2_set right?
   Does anything in the command chain (mdp/commands.py _update_command, D2 ramp, r1 / r2a2 / r3 stage machines,
   stance gate in phase4_r2_env_cfg.py) overwrite or mis-handle a row with vy != 0 and D2 kind 0? Which existing
   rewards act on these rows (is lateral tracking rewarded or penalised by any term)?
4. Is 0.75 % of rows enough, or should the cohort also draw from sprint-cohort rows? Any risk to low-speed rows that
   share the same pool?
5. Anything else that would make this run fail or regress the sprint, stance or low-speed behaviour.
Short, ordered by severity. No code changes.
