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

## r6a2, r6a3 and r6b (30 Nov 2026, 20:30)
r6a2 @70 (lateral share 0.8, row weight 3): lateral gate met - commands 0.25 / 0.5 / -0.5 give 0.19 / 0.47 / -0.45 at
vx 0 and 0.16 / 0.35 / -0.34 at vx 2; obstacles 11 -> 14 / 18, corner payload 12 -> 14 / 17, launch and dash kept.
Base from here.

r6a3 (reverse teacher, Codex: go): reverse is learned (-0.25 / -0.5 / -0.75 / -1.0 -> -0.30 / -0.51 / -0.75 / -0.96 at
@70) but NOT promoted. As reverse comes in, the delayed sprint loses margin, in every checkpoint from 30 on:
| | -1.0 cmd | 40 ms dash held | Kp 1.2 + 30 ms | friction 0.2 + 20 ms launch (height / hip) | payload | obstacles |
| r6a2 @70 | -0.49 | 5.99 | 6.16 | 0.391 / 13 | 14 / 17 | 14 / 18 |
| r6a3 @20 | -0.64 | 5.98 | 6.13 | 0.387 / 13 | 13 / 17 | 9 / 18 |
| r6a3 @30 | -0.78 | 4.73 | 6.12 | 0.343 / 51 | 13 / 17 | 12 / 18 |
| r6a3 @40 | -0.96 | 4.16 | 3.79 | 0.372 / 48 | 11 / 17 | 11 / 18 |
| r6a3 @70 | -0.96 | 4.11 | - | 0.286 / 61 | 11 / 17 | 12 / 18 |
The one launch case that breaks is friction 0.2 with 20 ms, about 5 s into the sprint (not the launch itself). Cause
not established; the damage follows the reverse speed, not the update count. Parked: needs a version that keeps the
sprint rows fixed (e.g. a higher BC weight on delayed sprint rows, or a smaller reverse target such as -0.75).

r6b (slopes; Codex: no-go as first written, go after its changes): two appended columns (pyramid descend / inverted
climb, 7.5 % of envs each, tan 20 -> tan 30 deg with the row), episodes start along a pyramid axis, moving commands
straight 1 - 2 m/s, standing draws kept, wheel friction on these envs 0.75 - 1.5, BC weight x 0.25 on moving slope
rows (rl/r6b_bc.py), planar overspeed penalty (weight 2). Probe of the base on these tiles: failures 14 per 1000
env-seconds (4 - 6 elsewhere), 36 % of downhill steps more than 0.5 m/s above the command; the wheels are off the
ground about 70 % of the descent, and a wheel overspeed brake on the wrapped policy changed nothing.
Started from r6a2 @70 with r6a2's lateral settings, no reverse teacher.

## Top speed (owner, 30 Nov evening): what limits it
Steady 0 ms dash of r4s @89 (6.14 m/s): each wheel touches the ground about 20 % of the time, the wheels turn at
39 - 40 rad/s (3.3 m/s rim speed, their limit) and the legs add the remaining 2.8 m/s by sweeping back in stance.
The rear knee is at its torque-speed limit 68 % of the time (joint speed up to 18 rad/s against a no-load speed of
12.15), the front knee 26 %, the wheels 32 - 39 %; the thighs only 6 - 14 % (10 rad/s of 24.3). Deeper rear-knee
folds on r4s @89 gave at most +0.02 m/s at 0 ms. So the knee and wheel motors are the binding limit; the unused
margin is in the thighs. Next lever to probe: more thigh sweep with less knee extension speed in stance.

## r6b result and Codex verdict (30 Nov 2026, 21:30)
r6b @50 / 70 / 89 from r6a2 @70: slopes unchanged (2 m ramps, cmd 1, peak on 20 / 25 / 30 deg 1.77 / 2.21 / 2.71 ->
1.72 / 2.14 / 2.59; completion 8/9 -> 7/9) and the same out-of-range losses as r6a3 (40 ms dash held 5.99 -> 2.8 - 3.4,
friction 0.2 + 20 ms sprint hips 13 -> 40 - 59 deg, payload 14 -> 10 - 11 / 17, obstacles 14 -> 10 - 12 / 18).
In-range dash, pushes, launch at friction >= 0.25, lateral, mid speed, stance unchanged. Not promoted.
Further no-training probes, all negative: wheel overspeed brake (no effect), level-gravity observation (worse, falls),
acting on the previous observation at 0 ms for the sprint (slower, leg contacts).
Checked and ruled out: hip targets in the normal dash did not drift across r5t -> r6a -> r6a2 -> r6a3 / r6b.
The loss sets in between updates 20 and 30 of r6a3, i.e. when the 30-update ramp ends.
Codex: (1) most likely continued fine-tuning on the shared teacher mix eroding conditions under-represented in
training; (2) drop slope training for now - the base already crosses 20 - 30 deg ramps at 2 m/s; (3) keep r6a2 @70 as
the release candidate. Owner decides whether slopes and reverse get another attempt.
