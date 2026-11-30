# rl_ownfast r6, agreed plan (Claude + Codex, 30 Nov 2026) - not started; needs the owner's go-ahead

Sources: 14_claude_plan_r6.md (measurements), 15_codex_plan_r6.md, Codex's cross-critique (six points, all settled).
Three sequential runs, each from the last checkpoint that passed the full gate (r5t if it passes, else r4s @89),
4096 envs, lr 2e-5, 90 updates, screen at 30. Actor observation, network, action scales and PD gains unchanged.

## Run 1 (r6a): launch hip hold + lateral up to 0.5 m/s (teacher-only, no env physics change)
C. Hip-hold teacher. Rows chosen by observables only (no launch timer: the actor cannot see one): straight command in
   all six frames (|vy| < 0.05, |wz| < 0.1), not stance, not a moving stop, not turning / lateral rows.
   hip label = anchor hip - clip(2 * dead(q_hip, 0.10 rad), +-0.15 rad) / 0.125, hip weight 1; other outputs as
   inherited. Fallback k 1, band 0.17 if the stronger one fails the sprint gate. Friction stays 0.25 - 1.5 in this
   pass; a 0.20 - 0.40 launch cohort is added later only if the 0.20 gate is missed.
   Before training (wrapped base, paired seeds): launches and stop-relaunches at friction 0.2 / 0.25 / 0.4 / 1.0 and
   delays 0 / 15 / 20 / 30 ms; 6-seed dash per delay; obstacles, pushes; action clipping.
   Gate: friction 0.2: min height >= 0.37 m, front hip <= 20 deg; 0.4: >= 0.375 m, <= 15 deg; no falls / contacts;
   time to 3 m/s within 0.15 s of the base.
A1. Lateral cohort on flat, unloaded rows (own flag; D2's six kinds untouched): |vy| U(0.1, 0.5), random sign,
   vx 0 or U(0, 2), wz 0. Label = anchor at the lateral command that gives the requested speed, from a table measured
   at vx 0, 1 and 2 (the response is coupled to vx: cmd 1 gives 0.48 / 0.44 / 0.34); weight 1.
   Gate: both signs, vx 0 and 2: |vy| 0.25 and 0.5 within 0.15 m/s, forward error <= 0.25 m/s, yaw rate <= 0.10 rad/s.
   deploy.yaml lateral limit goes to +-0.5 only after this gate; the present gait tops out near 0.55 m/s.
Each teacher wrapper is screened alone on the base first; both behaviours are gated on the joint checkpoint.

## Run 2 (r6b): slope column, 15 % of envs
Append r6_slope after the Arm15 grid (other shares 0.2465 / 0.306 / 0.2635 / 0.034); 20 -> 30 deg over the rows; the
cohort starts at 20 deg and unlocks 25 and 30 after climbing, descent, stop and restart pass at the grade below.
Resets at toe and crest heading along the grade; no dashes; |vx| <= 2 m/s at first; 25 % stop-and-restart episodes;
wheel friction on the column >= max(0.60, tan(grade) + 0.15). Labels: base, wheels 1, hip / thigh / knee 1 -> 0.35
while moving, frozen anchor on stop rows. Rewards on slope rows only: along-grade speed tracking (weight 1),
downhill braking reference 0.5 m/s^2; D2's absolute nose-down braking term masked there.
Update sub_terrains / num_cols / dash_terrains / dash_frac_by_terrain / terrain_target_caps together; CPU test of
every column-index user (loaded_col, rough_col, flat_col) before GPU time.
Before training: base on >= 6 m grades, both directions, cmd 1 / 2 / 3.5, 0 and 10 kg, restart and downhill stop.
Gate (friction >= 0.8): 10 / 10 each direction at 20 / 25 / 30 deg, cmd 1 and 2, 0 kg (10 kg staged through the
lower grades first); 30 deg uphill >= 1.5 m/s at cmd 2; downhill <= 2.4 m/s; stop <= 4.5 m from 2 m/s; restart
rollback <= 0.25 m. Known gaps today: cmd 1 descends at 2.1 / 2.7 m/s on 25 / 30 deg; 10 kg at 30 deg falls.

## Run 3 (r6c, exploratory): lateral 0.5 - 1.0 m/s
No teacher exists (gait saturates at 0.55; cmd 3 falls). Lateral rows 0.5 < |vy| <= 1.0: vy tracking reward (r2
shape, weight 1), forward 0.5, yaw-rate cost 0.25, leg BC -> 0.2, wheel BC -> 0.5; scrub cost only if the policy
slides under load. Gate: |vy| 1.0 within 0.25 m/s with the run-1 gates kept. +-1 m/s is not promised.

## Promotion rule for every run
Held speed within 0.05 m/s and 100 m time within 0.15 s of the starting base at 0 / 15 / 20 / 30 ms (6 seeds); no new
failures in pushes, obstacles, stance, low speed, stops; r5t's mid-speed rms kept within 0.05 m/s.
Not doing: wheel spin-up limit (measured worse), hip PD gain change, global friction floor, another fold sweep.

## Run 1 result and r6a2 (30 Nov 2026, 19:00)
r6a @70 (from r5t @70): launch gates met (friction 0.2: 0.327 m / 33 deg -> 0.381 / 14; 0.4: 0.359 / 21 -> 0.380 / 10),
dash unchanged or slightly up, obstacles 8 -> 11 / 18, corner payload 9 -> 12 / 17, pushes 17 / 17, mid-speed and
stance kept. Lateral: 0.5 command 0.14 -> 0.34 m/s, 0.25 -> 0.06: the student copied about 55 % of the teacher's
step with lateral rows at 0.67 - 0.75 % of rows, weight 1, 90 updates. Gate (within 0.15) missed.
Owner: more lateral before slopes. r6a2 = the same stage again from r6a @70 with a stronger lateral signal and
nothing else changed: lateral share of the free flat rows 0.5 -> 0.8 (about 1.2 % of rows) and BC weight of the
lateral teacher rows 1 -> 3 (in the BC loss a row weight of 3 counts like three rows). Lateral teacher and table stay
r5t @70 (the table belongs to that policy; the anchor is now r6a @70, which already holds the hips, so the measured
hip error and with it the hip correction are small: no stacking). Not reviewed by Codex (usage limit).
Gate: lateral 0.25 / 0.5 within 0.15 m/s at vx 0 and 2, both signs; everything else not below r6a @70.
