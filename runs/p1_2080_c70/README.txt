p1 @2080 (28 Nov 2026) - POSTURE student of e6 @2000, midway checkpoint (70 actor updates). Trained network, no
wrapper. Same 360 -> 16 contract, deploy files = the base's (limit 7.0, kp / kd unchanged). Evaluate model_2080_jit.pt.
How it was made: e6 @2000 trained to copy a posture "teacher" (e6 with four corrections that act only at sprint
commands: front knees bent 0.18 rad more with the thigh 0.03 rad back, hips 0.02 rad outward, rear legs extended in
proportion to nose-up with a tight cap, wheels allowed 1 rad/s more with the drive faded out below 40 rad/s). Labels on
every row commanded above 5 m/s on all terrains; every other row held to e6. Run p1, tools/d5_run_p1.sh.
The team lead's posture requirements: wheel spacing always, launch nose dip <= 3-4 deg, no nose-up (2 deg allowed), no tuck
in / out, mean peak of 12 seeds at no delay >= 6.0, wheels <= 40 rad/s.

Measured vs e6 @2000 (team evaluator, measured leg curve, sensor noise on; pitch + = nose down):
  mean peak of 12 seeds, 0 / 30 ms delay 6.046 / 6.006 m/s        (e6 6.033 / 6.105)
  sprint trunk pitch                     -1.8 deg (nose-up)       (e6 -6.2)
  launch dip, mean / worst seed          3.0 / 3.0 deg            (e6 3.0 / 3.0)
  same-side spacing, median / p5         379 / 294 mm             (e6 362 / 273; standing 537)
  closest wheel distance, dash 0 / 30 ms 284.3 / 204.7 mm         (e6 263.8 / 204.8)
  tracks front / rear                    381 / 368 mm             (e6 344 / 326; standing 395)
  hips front / rear (- = inward)         -1.3 / -2.5 deg          (e6 -4.1 / -6.7)
  wheel speed max (dash eval)            39.8 rad/s               (e6 38.4)
  time requested torque >= 95 % of limit wheel 19.3 / knee 26.4 / thigh 4.2 %   (e6 6.2 / 30.2 / 18.8)
  falls / self-contacts in 24 dashes     0 / 0
  command 3: as e6. command 5: spacing 397 / 329 (e6 384 / 314), tracks 342 / 342 (324 / 327), pitch -0.7.
  command 7 + 30 ms: 5.90 m/s, pitch -2.1, closest wheel distance 225.9 (e6 213.1).
  command 7 + 10 kg centred 5.56 m/s (e6 5.37); + 10 kg 7 cm forward 5.43 (e6 5.19), launch dip there 7.0 (as e6).
  battery /93, noise seeds 0 / 1 / 2     86 / 86 / 86             (e6 86 / 87 / 83; d2g @1528 87 / 85 / 85)
      obstacles /18                      17 / 17 / 17             (e6 17 / 18 / 14); pushes 23 / 23 / 23; PS payload 7 / 7
      self-contact cases /18             1 / 1 / 0                (e6 1 / 0 / 3)
  obstacle group on six noise seeds      98 of 108                (e6 97, d2g @1528 101)
  obstacle wheel gap over 54 noisy runs  min 169.8, 5th lowest 181.9, 2 below 180   (e6 min 176.6, 2 below 180;
                                         d2g @1528 min 169.1): the MINIMUM is 6.8 mm under e6's.
  sprint-turn yaw, commands 6 / 7        0.27 / 0.21 rad/s        (e6 0.26 / 0.19); forward speed in the turn
                                         4.90 / 5.05 m/s          (e6 5.07 / 5.33): slower in sprint turns.
NOT measured: limit shares and wheel speed over the whole battery (pushes, obstacles), anything with real robot
delay. NOT addressed: mid-speed posture (commands 3.5-5: track ~340, hips ~4.4 deg inward), the 3-4 deg nose-down
cruise at 1-3.5 m/s, launch dip with the payload forward, and e6's other listed weaknesses (collab/LEFT_FOR_LATER.md).
Fallbacks: e6_2000_c70.zip, d2g_1528_c70.zip.
15f983e75b597bd889dcd007cc018cb1 *model_2080_jit.pt
db9a6cdf13d0930afc4c76259f727f1e *model_2080.pt
