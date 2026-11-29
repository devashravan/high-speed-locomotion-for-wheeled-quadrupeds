s3d @2270  -  speed candidate, 29 Nov 2026
==========================================
A trained network, no wrapper, no command correction. Same 360 -> 16 contract as p2 @2160 (runs/all_obj).

Files
  model_2270_jit.pt   TorchScript policy to deploy, 360 -> 16 (forward command clip 7.0)
  model_2270.pt       training checkpoint (actor, critic, estimator, optimiser)
  params/deploy.yaml  byte-identical to runs/all_obj/params/deploy.yaml (the file every screen below ran with;
                      gains and actuator values unchanged). The run's own copy differs in one line only: the
                      forward command limit, 4.25 there, 7.0 here.
  params/agent.yaml, params/env.yaml   of the training run s3d

Lineage
  p2 @2160 -> s3b @2260 -> s3d @2270.
  s3b: p2 trained 100 actor updates to copy a sprint teacher = p2 + deeper rear-knee fold while the rear thigh swings
       forward (0.12 rad) + rear knee 0.02 rad straighter. Labels only on straight, flat, unloaded rows commanded
       above 5 m/s; every other row held to p2.
  s3d: started from s3b @2260, hold target still p2 @2160, teacher = p2 + the same fold + rear thigh 0.01 rad back +
       rear knee 0.02 rad straighter + front knee 0.025 rad shorter (this widens the wheel distance and lowers the
       nose). 2270 is the first checkpoint after the actor was released (10 critic-only updates, then the copy).

Measured (team evaluator on Mars, measured leg curve, braking at the plateau, sensor noise on; pitch + = nose down)
  FLAT DASH, top command, 12 seeds       s3d @2270         p2 @2160 (36 seeds)   s3b @2260 (36 seeds)
  mean peak, no delay / 30 ms delay      6.139 / 6.101     6.049 / 6.025         6.165 / 6.146
  closest same-side wheel distance (mm)  287.0 / 201.7     283.2 / 197.5         277.9 / 194.9
  trunk pitch (deg)                      -2.0              -1.8                  -2.2
  launch dip (deg)                       3.2               3.1                   3.2
  spacing median / worst 5 % (mm)        386 / 301         380 / 295
  tracks front / rear (mm)               381 / 368         374 / 362
  wheel speed max (rad/s)                39.8              39.7                  39.7
  time >= 95 % of limit, wheel/knee/thigh 16.8 / 26.9 / 11.1 %   17.8 / 26.3 / 3.3 %
  falls / self-contacts, 24 runs         0 / 0
  OBSTACLE GROUP, 18 cases x noise seeds 0 / 1 / 2:  18 / 17 / 17 = 52 of 54   (p2 53 of 54)

NOT measured for this checkpoint (29 Nov, 17:00)
  36-seed dash, obstacle group on six seeds, 10 cm blocks contact test, the 93-case battery, turning, braking,
  posture at commands 3 / 5 and with payload, tracking at mid commands.
  For its parent s3b @2260 these were: battery 87 / 85 / 86 (p2 87 / 86 / 87), obstacle wheel distance min 176.0 mm
  (p2 180.9), obstacle group six seeds 103 of 108, blocks 1 run of 12 with a wheel contact.

Known issues
  - BRAKING CURVE (Discord 29 Nov: "torque speed curve will be used in the evaluation, for the braking you can just
    flip the motoring curve"). Not measured for this checkpoint. Under the flipped law as we read it (braking limit =
    motoring curve) p2 @2160, s3b @2260 and s3c @2260 all pass only 26 to 29 of 54 obstacle runs and touch wheels in
    11 to 16 of 36 delayed dashes; expect the same here.
  - Everything listed under "Known issues" in runs/all_obj/README.txt (tracking at mid commands, stack cases) is
    inherited unchanged: every row below command 5 is held to p2.
  - Obstacle scores of this family swing between 44 and 54 of 54 from one checkpoint to the next on three seeds.

md5
  4bcbcfe74088dcb2d69f208faf451029 *model_2270_jit.pt   (same file as Mars ckpt/pkg_s3d_2270_c70/model_jit.pt)
  08c0cd417f186c1f8c569401b3e8be18 *model_2270.pt
