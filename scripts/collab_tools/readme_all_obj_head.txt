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
