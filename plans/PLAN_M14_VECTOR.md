# Plan m14: full-vector tracking, middle-ground gait in turns, peak at command 6.5 (1 Dec 2026)

Team lead's order (1 Dec ~05:00): track (vx, vy, wz) together, zeros included; lift the feet a bit more than m13 in
turns, less than teammate E; better vx AND yaw; peak ~6.4 at a command of 6.5 (never above 6.75); lower 100 m time;
nothing else sacrificed. No teammate E and no old checkpoint as a teacher of the gait.

## What the teacher is (no training yet)

One stateless wrapper around m13 @2980 (`collab/tools/mk_vteacher.sh`, laptop jit `rith-eval-local/out/gov/X5/final.pt`,
Mars `ckpt/pkg_ps_tv5`). It is m13 EXACTLY (max action difference 0.0 on 4096 random histories) for straight commands
-1..6, small steering (|wz| <= 0.2, |vy| <= 0.1, so the dash line driver is untouched), on the spot and in reverse.
Four rules, innermost first:
1. `deltalat.py` sideways inside the trot (forward >= 3.6): m13's action + only the CHANGE our own p4_track2 @6998 makes
   in its leg targets when shown the sideways command (both donor calls see the same joint state, so its wide stance
   never enters; donor sees at most 0.6 m/s sideways).
2. `bturn.py` yaw inside the trot: m13 believes it runs straight (yaw command hidden, gyro shifted), left/right wheel
   speed difference, feet to the outside (bank), m13's own small-yaw front-leg posture scaled up, outward slide
   cancelled through rule 1, forward capped at 5.3 in a hard turn (the sprint gait cannot turn; the 5 m/s trot can).
3. `gshift.py` below the wheel ceiling ("carried frame"): m13 does its on-the-spot stepping turn / side step and the
   wheels carry the trunk forward at the measured wheel speed.
4. `topmap.py`: asked 6.0-6.5 is shown as 6.0-7.0, so asked 6.5 = m13 at 7 (peak 6.444 in 12 s from standing).

## Teacher results (laptop, 8 s from standing, noise on; tools/vec_scan_X5.txt, gait_lift)

RMS error over 43 commands: vx 0.82 / vy 0.19 / wz 0.09 (m13 on its 19: 0.84 / 0.33 / 0.09; teammate E 0.66 / 0.12 / 0.15).
Turns at 5 m/s: front wheels 40-60 mm, rear 25-40 mm, ~0 % all-four flight (m13 2-17 mm; teammate E 55-90 mm, 23 %).
Ten command-switch schedules at 0 / 20 ms: no fall, no self-contact (tools/vec_sched_X5.txt).

Known defects of the teacher (fixes being screened now, X7-X9):
- roll spike 13-17 deg in the first 0.1 s after a STEP in the yaw command (m13 5-11 deg);
- (5, 0.5, 0.5): the sideways part is lost (vy 0.01); 1 m/s sideways at 5 m/s gives 0.5;
- at 6-6.5 with yaw 0.5 it slows to ~4.3 (m13 4.2; the turn costs speed, but less than in m13);
- 15 / 25 deg slopes and payload with combined commands: not measured.

## Update 06:25: teacher XV1 = veto(topmap(m13), X9)  (Mars package ckpt/pkg_ps_tv6)

- X5 FAILED the obstacle group on Mars: 47 / 108 (self-contacts everywhere). Cause: the line driver asks > 0.2 rad/s of
  yaw 47 % of the course time and the turn rule switched on. Dash / pushes of X5 were fine: 6.422 / 17.43 s / gap 287.0
  (= m13 exactly), pushes 94 / 102.
- X9 = X5 + yaw-error cap 0.15 rad/s and bank on the measured yaw: roll after a yaw step 9-12 deg (X5 16-17).
- `veto.py`: back to topmap(m13) when the trunk shakes (roll + pitch rate over 6 frames 2.0 -> 2.6 rad/s) or the
  yaw / lateral command changed by more than 0.03 -> 0.08 within the 6 frames (driver corrections; a remote command is steady).
- XV1 obstacles 97 / 108 (seeds 0-5: 17 16 14 16 17 17), m13's gate 84 / 96. Flat: (5,0,0.5) 4.01 / 0.42,
  (5,0,1) 3.49 / 0.66, (3,0,0.5) 2.87 / 0.53, (3,0.5,0) 3.08 / 0.50, (3,1,0) 3.17 / 0.97, (5,0.5,0) 4.73 / 0.42, (2,0,1) 1.88 / 0.93.
  The veto costs part of the trot-turn gain at 5 m/s (X9 4.18 / 0.49 at (5,0,0.5)); m13 there 4.02 / 0.36.

## The run (needs the team lead's go)

`mars_m6.sh go tv6 m14` with XT_M6_INIT_RUN=m13 XT_M6_INIT_CK=2980, 10 critic-only + 300 actor updates (as m12 / m13),
labels on every row (XT_M6_PCX=-100: where the teacher equals m13 this holds m13), lambda 1000, LR 2e-5,
new rows (patch_objd2.py, code ready, syntax-checked, not run yet): XT_M6_VEC=0.30 combined commands (vx 0.5-6.5: 40 %
yaw, 35 % sideways, 25 % both), XT_M6_LAT=0.15 pure sideways kept, XT_M6_TOP=0.2 straight 5.6-7.0 rows for the top map.
Smoke (13 updates, 256 envs) first; ~6 s per update on Mars => ~35 min.

Gates (student, against m13 on the same seeds): peak at command 6.5 >= 6.42 (0 ms) and 100 m <= 17.43 s; 0 of 36
self-contacts at 0 / 10 / 20 ms; obstacles >= 84 / 96; pushes >= 62 / 69; no leg spread at friction 0.2-1.0; launch dip
<= 4 deg; pure sideways +-1 and turn on the spot 0.90 kept; 25 deg slope >= 1.5; vector table at least half of the
teacher's gain on every combined command, lift bands as above, roll p95 <= 6 deg in turns.

## 100 m time

This run does not lower it at command 7 (the teacher is m13 there). What it gives: the same peak at a command of 6.5.
The 1.5 s lost in the launch is the only big lever; it is held back by the first obstacle 4 m after the start.
Next, separately: GPT 197's rear-touchdown timing in the 4-5.7 m/s phase (expected 0.10-0.15 s) as its own probe.
