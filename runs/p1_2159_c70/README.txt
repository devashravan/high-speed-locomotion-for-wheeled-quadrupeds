p1 @2159 (28 Nov 2026) - POSTURE student of e6 @2000. Trained network, no wrapper. Same 360 -> 16 contract, deploy
files = the base's (limit 7.0, kp / kd unchanged). Evaluate model_2159_jit.pt.
How it was made: e6 @2000 trained for 150 updates to copy a posture "teacher" (e6 with four corrections that act only
at sprint commands: front knees bent 0.18 rad more with the thigh 0.03 rad back, hips 0.02 rad outward, rear legs
extended in proportion to nose-up with a tight cap, wheels allowed 1 rad/s more with the drive faded out below
40 rad/s). Labels on every row commanded above 5 m/s on all terrains; every other row held to e6.
The team lead's posture requirements: wheel spacing always, launch nose dip <= 3-4 deg, no nose-up (2 deg allowed), no tuck
in / out, mean peak of 12 seeds at no delay >= 6.0, wheels <= 40 rad/s.

Measured vs e6 @2000 (team evaluator, measured leg curve, sensor noise on; 12-seed dashes; pitch + = nose down):
  mean peak, 0 / 30 ms delay             6.045 / 6.032 m/s        (e6 6.033 / 6.105)
  sprint trunk pitch                     -1.9 deg (nose-up)       (e6 -6.2)
  launch dip, mean / worst seed          3.0 / 3.0 deg            (e6 3.0 / 3.0)
  same-side spacing, median / p5         379 / 295 mm             (e6 362 / 273; standing 537)
  closest wheel distance, 0 / 30 ms      285.2 / 204.4 mm         (e6 263.8 / 204.8)
  tracks front / rear                    380 / 368 mm             (e6 344 / 326; standing 395)
  hips front / rear (- = inward)         -1.3 / -2.5 deg          (e6 -4.1 / -6.7)
  wheel speed max                        39.8 rad/s               (e6 38.4)
  time requested torque >= 95 % of limit wheel 18.2 / knee 27.1 / thigh 3.5 %   (e6 6.2 / 30.2 / 18.8)
  falls / self-contacts in 24 dashes     0 / 0
Posture at other commands (3 noise seeds): command 3 as e6; command 5 spacing 396 / 329 (e6 384 / 314), tracks
340 / 339 (324 / 327); command 7 + 10 kg centred 5.56 m/s (e6 5.37), + 10 kg 7 cm forward 5.42 (e6 5.19), launch dip
there 7.0 deg (as e6).
NOT yet measured when this file was written: the 93-case battery, obstacle wheel gap, sprint-turn yaw on six seeds,
limit shares and wheel speed over the whole battery. Mid-speed posture (commands 3.5-5) and the 3-4 deg nose-down
cruise at 1-3.5 m/s are NOT addressed by this checkpoint. e6's other listed weaknesses still apply
(collab/LEFT_FOR_LATER.md). Fallbacks: e6_2000_c70.zip, d2g_1528_c70.zip.
7bcc17b7a2ee15f0a0edd6490976b153 *model_2159_jit.pt
40b3cd4c6df81089194a83b1f31ca7af *model_2159.pt
