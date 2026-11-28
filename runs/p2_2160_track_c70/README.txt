p2 @2160 + command correction  (29 Nov 2026)  -  SUBMISSION CANDIDATE
=====================================================================
The current policy p2 @2160 with a command correction built into the policy file. No training: the
network weights are exactly those of p2 @2160.

Files
  model_2160_track_jit.pt   TorchScript policy to deploy, 360 -> 16 (p2 @2160 behind the correction)
  model_2160_plain_jit.pt   p2 @2160 without the correction (same weights), for comparison
  model_2160.pt             training checkpoint of p2 @2160
  pwrap.py                  the wrapper source (collab/tools/pwrap.py); build line below

What the correction is
  p2 runs slower than asked in the middle range (command 4 gives 3.32 m/s). A lookup table in front of
  the network adds a bump to the forward command in every history frame, so the speed matches the request:
    command   1.5   2     2.5   3     3.5   4     4.5   5     5.5   6.2
    bump      0     0.10  0.22  0.57  0.63  0.49  0.31  0.12  0.10  0      (linear in between; 0 outside)
  Build:  pwrap.py model_2160_plain_jit.pt model_2160_track_jit.pt \
          "cmap=1.5:0/2:0.10/2.5:0.22/3:0.57/3.5:0.63/4:0.49/4.5:0.31/5:0.12/5.5:0.10/6.2:0"
  Gains, actuator values and deploy.yaml are unchanged (forward command clip 7.0).

Measured (judge-style evaluator, measured leg curve, braking at the plateau, sensor noise on)
  Speed held for each forward command (3 seeds):
    command        1     1.5   2     2.5   3     3.5   4     4.5   5     5.5   6     6.5
    p2 plain       0.80  1.31  1.92  2.38  2.73  2.95  3.32  4.01  4.80  5.42  5.77  5.91
    with the map   0.80  1.31  2.02  2.55  2.97  3.49  4.00  4.52  4.98  5.52  5.77  5.91
  Flat dash, top command, 12 seeds: mean peak 6.051 m/s (30 ms delay 6.023); closest same-side wheel
    distance 283.6 mm (212.4 with delay); no falls, no self-contact; trunk pitch -1.8 deg (nose up),
    launch dip 3.1 deg; wheel spacing 380 / 295 mm; tracks 374 / 362 mm; wheels 39.8 rad/s.
    All identical to p2 plain (the map is zero at the top command).
  Launch dip 3.0-3.7 deg at every command (worst seed 3.9); cruise pitch +2.1 .. -1.9 deg.
  Turning at command 4 with yaw 0.5: forward 3.57 m/s, yaw 0.38 / 0.37 rad/s (p2 plain: 3.14, 0.41 / 0.40).
    Commands 1 and 2: as p2.
  Braking from commands 2 / 3 / 4 / 5 / 5.5 to 0: speed at the stop command 2.01 / 2.98 / 4.02 / 4.98 /
    5.54; stopping distance 0.51 / 0.94 / 1.57 / 2.34 / 2.73 m; no falls, no self-contact.
  Battery, noise seeds 0 / 1 / 2: 87 / 86 / 87 of 93; obstacle group 18 / 17 / 18; self-contact 0 / 0 / 0;
    closest wheel distance on obstacles 180.9 mm. Six-seed obstacle group: 105 of 108.
    All identical to p2 plain.

Known issues
  - BRAKING CURVE. The review meet said "for braking, flip the existing curve for now". With braking
    limited like driving (zero torque past 12.2 rad/s at the knee) this policy has self-collisions:
    flat dash with 30 ms delay 16 of 36 runs, obstacle group 8 / 12 / 9 of 18, battery 77 / 80 / 77.
    Flat dash without delay, turning, pushes and payload are unaffected. Under plateau braking (the
    evaluator as given) none of this occurs. Details: plans/braking_tracking_fix_plan.md.
  - Commands below 2 are short (1 -> 0.80, 1.5 -> 1.31). Commands 6-7 are the speed ceiling (5.77-5.96 held).
  - The two stack cases of the battery fail on every seed, as for every parent policy.

Team's official eval script, default LINEAR leg law, no sensor noise (one run of the 93 cases)
  p2 plain: 85 of 93.   With the map: 85 of 93.   Identical: flat, turning, push, payload, slip and gain
  groups all pass (A 4/4, B 11/11, C 7/7, D 23/23, F 10/10, G 11/11); obstacles 16 of 18 (two 10 cm block
  cases fail); stack group 3 of 9.
