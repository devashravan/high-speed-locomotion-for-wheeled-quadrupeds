p3 @2319  (28 Nov 2026, ~19:20 Mars time)  -  REJECTED at the full gate (obstacle wheel gap, battery); see the end
=====================================================================================================
Tracking student of p2 @2160. Lineage: d2g 1528 -> e6 2000 (motor limits) -> p1 2080 (sprint posture) -> p2 2160
(mid / low speed posture) -> p3 2319 (command tracking).

Files
  model_2319_jit.pt   TorchScript policy, 360 -> 16, forward command clip 7.0 (the "c70" package used in every test)
  model_2319.pt       training checkpoint (actor, critic, estimator, optimiser)

How it was made
  Teacher "cm2" = p2 @2160 fed a corrected forward command in every history frame (no training; collab/tools/pwrap.py,
  cmap=1.5:0/2:0.10/2.5:0.22/3:0.57/3.5:0.63/4:0.49/4.5:0.31/5:0.12/5.5:0.10/6.2:0). The student started from p2 and was
  trained 10 warm-up + 150 updates (LR 2e-5) with the teacher's outputs as labels on rows commanded 0.5-6.3 m/s,
  everything else held to p2 (collab/tools/d5_run_p3.sh). Same gains and actuator values as every earlier package.

Measured (judge's evaluator, measured leg law, sensor noise on)
  Flat dash, command 7, 12 noise seeds: mean peak 6.055 m/s (30 ms delay: 6.039); dash wheel gap 284.0 mm (p2 283.6);
    trunk pitch -2.0 deg (nose-up), launch dip 3.1 deg; wheel spacing 382 / 296 mm; tracks 374 / 362 mm;
    share of the run at >= 95 % of the limit: wheel 18.4, knee 27.2, thigh 4.6 %; wheel speed max 39.9 rad/s.
  Speed held for each forward command (3 seeds):
    command   1     1.5   2     2.5   3     3.5   4     4.5   5     5.5   6     6.5
    p2 2160   0.80  1.31  1.92  2.38  2.73  2.95  3.32  4.01  4.80  5.42  5.77  5.91
    p3 2319   0.80  1.33  2.00  2.58  2.96  3.47  4.08  4.64  5.14  5.54  5.77  5.90
    Launch dip <= 3.6 deg at every command; cruise pitch +2.0 .. -2.0 deg.
  Turning at command 4 with yaw 0.5: forward 3.64 / 3.65 m/s, yaw 0.37 / -0.36 rad/s (p2: 3.14 at 0.41 / -0.40).
    Commands 1 and 2: as p2.
  Braking from commands 2 / 3 / 4 / 5 / 5.5 to 0: no falls, no self-contact; stopping distance 0.50 / 0.91 / 1.63 /
    2.42 / 2.77 m (p2 0.48 / 0.80 / 1.15 / 2.16 / 2.63 m from its lower speeds).
  Obstacle group, six noise seeds: 103 of 108 (p2: 105). Fails: 10 cm blocks x 3 (falls), mixed x 2 (self-collision).

Known weaknesses
  - Overshoots the command by 0.14 m/s at commands 4.5 and 5 (0.08 at 2.5 and 4).
  - Obstacles two cases below p2 on six seeds. The obstacle cases run at the top command, outside the band the
    teacher changed (there teacher = p2), so this is drift from the 160 updates, as in p1 @2159 and p2 @2239.
  - Commands below 2 are still short (1 -> 0.80, 1.5 -> 1.33); commands 6-7 are the speed ceiling.

FULL GATE (finished 28 Nov ~19:50 Mars time): FAILED - p3 @2319 is NOT the working base; p2 @2160 stays.
  Battery, noise seeds 0 / 1 / 2: 86 / 85 / 87 of 93 (p2: 87 / 86 / 87). Fails: 10 cm blocks (seeds 0, 1), mixed
    (seed 1), and the two stack cases every seed (as p2). Self-contact in 0 / 1 / 0 obstacle cases (p2: 0 / 0 / 0).
  Closest wheel distance on obstacles: 174.7 mm (p2: 180.9 mm) -> breaks the "wheels never closer than the parent" rule.
  Posture at commands 3 / 5 / 7: pitch +1.4 / -1.2 / -1.9 deg, launch dip 3.0 / 3.6 / 3.1; with 30 ms delay -2.1;
    10 kg: -1.0; 10 kg forward-high: launch dip 7.1 (e6: 7.0).
  Sprint turn (commands 6 / 7 with yaw 0.5): yaw 0.24 / 0.21 at forward 4.92 / 5.07 m/s (same as p2).
  Not measured: limit shares over the whole battery.
