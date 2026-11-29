all_obj  -  final package, 29 Nov 2026
======================================
The policy is p2 @2160 exactly as trained: a pure network, no wrapper, no command correction.

Files
  model_2160_jit.pt   TorchScript policy to deploy, 360 -> 16 (forward command clip 7.0)
  model_2160.pt       training checkpoint (actor, critic, estimator, optimiser)
  params/             deploy.yaml, agent.yaml, env.yaml of the run (gains and actuator values unchanged)

Checks added on 28-29 Nov (judge-style evaluator, measured leg curve, braking at the plateau, sensor noise on)
  Flat dash, top command, 12 seeds: mean peak 6.051 m/s (6.023 with 30 ms delay); closest same-side wheel distance
    283.6 mm (212.4 with delay); no falls, no self-contact; pitch -1.8 deg (nose up); launch dip 3.1 deg.
  Battery, noise seeds 0 / 1 / 2: 87 / 86 / 87 of 93; self-contact 0 / 0 / 0; closest wheel distance on obstacles
    180.9 mm. Obstacle group on six seeds: 105 of 108.
  Braking from commands 2 / 3 / 4 / 5 / 5.5 to 0: stopping distance 0.48 / 0.80 / 1.15 / 2.16 / 2.63 m; no falls,
    no self-contact.
  Team's official eval script, default LINEAR leg law, no sensor noise (one run): 85 of 93. Flat, turning, push,
    payload, slip and gain groups all pass; obstacles 16 of 18 (two 10 cm block cases); stack group 3 of 9.

Known issues
  - TRACKING. The policy runs slower than asked in the middle range:
      command   1     1.5   2     2.5   3     3.5   4     4.5   5     5.5   6     6.5
      speed     0.80  1.31  1.92  2.38  2.73  2.95  3.32  4.01  4.80  5.42  5.77  5.91
    A command-correction table that fixes commands 2-5.5 was built and tested, then dropped (29 Nov): it is a
    hand-made table in front of the network, and the rules do not say that is acceptable. A version trained into
    the weights (p3 @2319) was rejected: wheels closer than p2 on obstacles.
  - BRAKING CURVE. The review meet said "for braking, flip the existing curve for now". With braking limited like
    driving (zero torque past 12.2 rad/s at the knee) this policy has self-collisions: flat dash with 30 ms delay
    16 of 36 runs, obstacle group 8 / 12 / 9 of 18, battery 77 / 80 / 77. Flat dash without delay, turning, pushes
    and payload are unaffected. Under plateau braking (the evaluator as given) none of this occurs.
    Details: plans/braking_tracking_fix_plan.md in the repo.
  - Top speed is the ceiling of this gait: about 6.05 m/s peak, 5.96 held at command 7.
  - The two stack cases of the battery fail on every seed, as for every parent policy.

----- README of the p2 @2160 package as written on 28 Nov -----
p2 @2160 (28 Nov 2026) - POSTURE student of p1 @2080 for mid and low speed. Trained network, no wrapper. Same
360 -> 16 contract, deploy files = the base's (limit 7.0, kp / kd unchanged). Evaluate model_2160_jit.pt.
Lineage: d2g @1528 -> e6 @2000 (motor limits) -> p1 @2080 (sprint posture) -> p2 @2160 (mid / low speed posture).
How it was made: p1 @2080 trained 70 actor updates to copy a posture "teacher" = p1 with two corrections:
  below command 4: front knees 0.10 rad straighter, front thigh 0.05 rad forward, front hips 0.03 rad outward
  commands 3.5 to 5.5: hips outward, front 0.04 / rear 0.02 rad
Teacher output is the target on every row commanded between 0.5 and 5.5 m/s (all terrains); sprint rows and standing
held to p1. Run p2, tools/d5_run_p2.sh.
The team lead's posture requirements: wheel spacing always, launch nose dip <= 3-4 deg, no nose-up (2 deg allowed), no tuck
in / out, mean peak of 12 seeds at no delay >= 6.0, wheels <= 40 rad/s.

Measured (team evaluator, measured leg curve, sensor noise on; pitch + = nose down):
  SPRINT, 12-seed dash            p2 @2160            p1 @2080            e6 @2000
  mean peak 0 / 30 ms delay       6.051 / 6.023       6.046 / 6.006       6.033 / 6.105
  trunk pitch                     -1.8                -1.8                -6.2
  launch dip                      3.1                 3.0                 3.0
  spacing median / p5 (mm)        380 / 295           379 / 294           362 / 273
  closest wheel distance 0 / 30   283.6 / 212.4       284.3 / 204.7       263.8 / 204.8
  tracks front / rear (mm)        374 / 362           381 / 368           344 / 326
  wheel speed max (rad/s)         39.8                39.8                38.4
  time >= 95 % of limit w / k / t 17.8 / 26.3 / 3.3   19.3 / 26.4 / 4.2   6.2 / 30.2 / 18.8
  falls / self-contacts, 24 runs  0 / 0               0 / 0               0 / 0
  MID / LOW SPEED, 3 seeds per command: speed, launch dip, trunk pitch, tracks front / rear
  command 1    p2 0.80, 3.1, +2.1, 437 / 390      p1 0.84, 3.7, +3.3, 419 / 391
  command 2    p2 1.92, 3.0, +1.6, 376 / 371      p1 2.08, 3.8, +3.7, 354 / 383
  command 3    p2 2.73, 3.0, +1.3, 349 / 361      p1 2.86, 4.6, +4.3, 356 / 383
  command 3.5  p2 2.95, 3.0, +1.3, 359 / 363      p1 3.04, 4.1, +3.6, 347 / 376
  command 4    p2 3.32, 3.0, +0.4, 346 / 365      p1 3.47, 3.9, +2.2, 325 / 365
  command 4.5  p2 4.01, 3.2, -0.4, 361 / 367      p1 4.20, 3.9, +0.3, 328 / 346
  command 5    p2 4.80, 3.4, -0.9, 370 / 361      p1 4.88, 3.9, -0.7, 342 / 342
  STABILITY
  battery /93, noise seeds 0 / 1 / 2     87 / 86 / 87   (p1 86 / 86 / 86; e6 86 / 87 / 83; d2g @1528 87 / 85 / 85)
      obstacles /18                      18 / 17 / 18   pushes 23 / 23 / 23, PS payload 7 / 7, friction 10 / 10
      self-contact cases /18             0 / 0 / 0      (p1 1 / 1 / 0)
  obstacle group on six noise seeds      105 of 108     (p1 98, e6 97, d2g @1528 101)
  obstacle wheel gap over 54 noisy runs  min 180.9, 5th lowest 188.8, 0 below 180   (p1 169.8, e6 176.6, 1528 169.1)
  sprint-turn yaw, commands 6 / 7        0.24 / 0.21 rad/s, forward speed 4.92 / 5.07   (p1 0.27 / 0.21, 4.90 / 5.05)
  command 7 + 30 ms delay                5.92 m/s, pitch -2.1, closest wheel distance 224.2
Weaker than p1:
  speed at mid commands: 2 -> 1.92, 3 -> 2.73, 3.5 -> 2.95, 4 -> 3.32, 4.5 -> 4.01, 5 -> 4.80 (p1 2.08 / 2.86 / 3.04 /
  3.47 / 4.20 / 4.88): 0.08-0.19 m/s lower; these commands were already under their target.
  closest wheel distance in the dash 283.6 mm vs 284.3 (0.7 mm).
  front track at command 1 is 437 mm, wider than standing (395); at command 4 it is 346 (teacher 371, p1 325).
NOT measured for this checkpoint: limit shares and wheel speed over the whole battery (p1's: flat dash wheel above
40 rad/s 0.12 % of the run, 35 % rule broken only by the wheels in fast turns and the altered-motor cases).
NOT addressed: launch dip with 10 kg forward (7 deg), sprint turns slower than e6, top commands not reached, and the
inherited items (turning while driving, reverse, sideways, hard stop into reverse, stairs): collab/LEFT_FOR_LATER.md.
Fallbacks: p1_2080_c70.zip, e6_2000_c70.zip, d2g_1528_c70.zip.
8fc55e506f25a7cab61e07cf2fe3e00a *model_2160_jit.pt
f147c7306cb59ad436380db5cb82ebda *model_2160.pt
