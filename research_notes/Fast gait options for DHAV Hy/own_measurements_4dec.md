# Own measurements on the robot's simulator (4 Dec 2026, coordinator; all from logs, nothing estimated unless marked)

Tools: `D:\inter iit\collab\obj5\gait_audit.py` on physics-rate logs (0.5 ms) of 100 m dashes at command 7, wheel limit
W = 34 rad/s, measured motor curve, mirrored braking; "late sprint" = from 6 s to the finish. Contact = vertical wheel
force > 20 N after a 25 ms mean (the rolling contact chatters at kHz rate). Batteries: `zero5_sp_m36b.json` (36 seeds),
`zero5_gr_robust3.json` (12 seeds).

## 1. Current policy m36b @6997 (clean, low-flight trot), one dash, 0 ms delay
- Trunk speed mean 6.24, peak 6.40 (x1.025); pitch -1.8 +- 0.8 deg; height 0.386 +- 0.005 m.
- CORRECTION 4 Dec ~20:30: leg phases from the thigh angles / axle fore-aft motion (g3_phase.py) are FR 0.50, RL 0.55-0.57,
  RR 0.05-0.07 behind FL (hind legs ~0.06 of a stride behind their diagonal front leg; same-side separation ~0.44); the
  contact-based hind phases below are wrong (rear contact chatter). Robust3: RL 0.63-0.69, RR 0.12-0.18.
- Stride 245 ms (4.08 Hz), 1.53 m per stride. Wheels down 0 / 1 / 2 / 3 / 4: 11 / 29 / 54 / 6 / 0 % of the time
  (11 % airborne). Touchdown phase relative to FL: FR 0.50, RL 0.68, RR 0.19 (a trot whose hind wheels land ~45 ms
  after their diagonal front wheel; hind contacts are split into short bursts, so the hind phases are approximate).
- Front legs: stance 91 ms, swing 150 ms, duty 0.39, backward sweep of the axle relative to the trunk in stance
  2.8 m/s (thigh range 0.81 rad), peak vertical force 2.3 body weights.
- Hind legs: duty 0.38, sweep 2.3-2.4 m/s, thigh range only 0.36 rad, knee range 1.24 rad.
- Speed bookkeeping (load-weighted, front legs): absolute rim speed 3.66 m/s (wheel joint at its ~34-35 rad/s cap
  = 2.9-3.0 m/s, plus the backward rotation of the leg itself, which adds to the wheel's absolute spin) + leg sweep
  2.83 m/s - small slip = 6.24 m/s.
- Net horizontal ground force over the sprint is ~0 (front legs -3.7 N each, hind +4 N each): at steady speed the
  robot is not thrust-limited in this log; the stance foot simply cannot move backward faster.
- Share of samples at >= 95 % of the instantaneous torque limit (stance / swing): front thigh 25 % (7 / 18), hind
  thigh 6 % (4 / 3), front knee 23 % (5 / 18), hind knee 40 % (10 / 30; knee speed up to 21 rad/s, past its 12.2 rad/s
  no-load speed), front wheel 4 %, hind wheel 25 %.
- With 20 ms action delay: mean 5.61, peak 5.77, 0 % airborne, stride 276 ms; hind sweep drops to 1.3 m/s and the
  front thighs are at their limit 43 % of the time.
- 36 seeds (Mars): peak 6.43 / 6.37 / 6.30 at W 35 / 34 / 33; 100 m 17.52 / 17.71 / 17.90 s; 0 falls, 0 self-contacts;
  same-side wheel centre gap minimum 281-286 mm (wheel diameter 172 mm). With 20 ms delay: peak 5.79 / 5.73 / 5.67,
  100 m 18.87 / 19.05 / 19.24 s, 0 falls, 0 self-contacts. With a DRIFTING delay (0-20 ms, redrawn about every 100 ms):
  peak 6.07-6.20, 0 falls, but self-contacts in 22 / 21 / 13 of 36 runs (known open issue from objective 4).

## 2. The teammate's flying trot (Robust3) under the same wheel limit, same dash
- One dash (W 34): trunk mean 6.47, PEAK 7.46 (x1.153); the trunk's forward speed swings by 2.1 m/s within a stride;
  pitch -4 to +15 deg; height 0.474 +- 0.039 m.
- Stride 305 ms (3.28 Hz), 1.97 m per stride; trot phasing (FL 0.01, RR 0.02, FR 0.51, RL 0.51); airborne 53 %;
  stance 52-63 ms, swing ~250 ms, duty 0.19-0.21; peak vertical force 3.6-4.0 body weights; axle lift up to 0.43-0.48 m.
- Front legs: sweep 4.3-4.6 m/s in stance, thigh range 2.5 rad at up to 22 rad/s; thigh at >= 95 % of its limit 65-69 %
  of the time (54-58 % in swing); front knee 41-44 %; hind wheels 94-97 %.
- 12 seeds (Mars), peak / 100 m time / falls / self-contacts: W 40: 7.61 / 15.80 s / 0 / 7; W 35: 7.38 / 17.15 s /
  2 / 11; W 34: 7.10 / 16.86 s / 5 / 11; W 33: 7.15 / 18.00 s / 5 / 12. With 20 ms delay at W 34: 6.54 / 22.7 s / 6 / 12.
- So under the new wheel limit this gait still shows a 7.1-7.4 m/s PEAK (the leaderboard's Vmax), but its mean speed
  is only ~0.2 m/s above the clean trot, it self-collides in almost every run and falls in 2-5 of 12.

## 3. What follows directly from these numbers (inference, marked)
- The leaderboard's "Vmax" is the trunk's instantaneous peak. A gait with large leg swings makes the trunk surge
  (legs are 65 % of the mass): Robust3 peak / mean = 1.10-1.16, the clean trot 1.03. Much of the gap between our 6.4 and
  the 7.2-8.2 on the leaderboard can be trunk surge plus flight, not mean speed. (inference)
- Trunk speed = absolute rim speed + stance-leg sweep speed. The rim part is capped (~3.7 m/s incl. leg rotation).
  More speed needs a faster backward sweep of the stance legs: 2.8 m/s now, 4.3-4.6 in the flying trot.
- For a low-flight trot the sweep speed is tied to geometry: stance travel = sweep x stance time = 2.83 x 0.091 =
  0.26 m. In a trot the same-side front and hind legs move in opposition, hips are 0.447 m apart and wheels are 0.172 m
  across, so the stance travel cannot grow much without the same-side wheels meeting (gap now 281-286 mm centre to
  centre; the wheels touch at 172 mm). The flying trot escapes by a short stance (52 ms) and a long flight. (inference)
- Ways out that keep flight low (inference; to be checked against the literature and on the simulator): (a) let the
  same-side wheels pass side by side (front track narrower than hind track through hip abduction; an earlier check on
  the full model showed a 7 cm overlap clears with the front hips 0.3 rad further in, 15 cm with 0.4-0.5 rad);
  (b) a gait whose same-side legs do not move in opposition (pace-like); (c) make the hind legs sweep with the thigh
  (hind thigh range is 0.36 rad and its motor is at the limit only 6 % of the time), which a bound or gallop does by
  construction; (d) a higher cadence, which is limited by the swing reversal (knee and thigh at their limits in swing).
- Earlier rig results (15 Nov, old wheel 40 rad/s, open-loop pattern search): level-trunk trot thrust limit 7.0 m/s
  with the wheel-gap rule, 7.3 with front / hind splay, 7.4-7.7 with the gap rule and joint margins off; pronk 5.4;
  a bound was not found (fell within 0.35 s on a planar rig that had no pitch-rate initial condition). A scripted
  open-loop trot pattern + IMU feedback (`hold_gait.py`) held 6.45-6.81 m/s on the full 3D robot for 30-60 s.
