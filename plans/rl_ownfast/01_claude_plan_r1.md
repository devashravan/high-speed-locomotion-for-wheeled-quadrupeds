# rl_ownfast: Claude's plan, round 1 (29 Nov 2026)

Goal: one network that is more robust than p2 @2160 and faster, accepting a small compromise on each.
Every item names its evidence: [repo] = measured in this repo, [crit] = the 2,022-run critique
(`analysis/all_obj_critique/REPORT.md` in the main checkout), [paper] = published work I am confident exists.

## Facts that drive the plan
- F1 [repo CHANGES.md 29 Nov]: the organiser confirmed braking torque follows the flipped motoring curve in
  evaluation. Under it p2 touches wheels in 16 of 36 dashes at 30 ms delay and passes 29 of 54 obstacle runs.
  No policy has been trained under this law (`leg_motor_law` trains "brake 0.7-1.0" of full torque).
- F2 [repo README_29nov]: m1 @2460 is one network at 6.52 / 6.47 m/s peak (p2: 6.05 / 6.03) with battery
  83 / 83 / 85 (p2 87 / 86 / 87). Open: top-speed side pushes, launch dip 4.4 deg, thigh 32.9 % and knee 31.4 %
  of the 35 % rule. Its sprint donor (tqwa) touches wheels in 32 of 36 delayed dashes under the flipped law.
- F3 [repo, env.yaml of the p2 run]: training already has 10 kg corner payloads (30 %), action delay 0-30 ms,
  friction 0.25-1.5, and D-cohort turn / hard-turn / stop commands. Pushes are trunk-only and lateral-only.
  The self-contact termination is on flat tiles only (`XT_B_TERM_ALL` unused). Kp is never varied.
- F4 [repo joint_bc.py]: every stage since e6 is PPO + 100 x BC to the parent, with standing and straight-sprint
  rows held to the parent at weight 1 and turn rows held to the parent at 0.2. Whatever the parent does wrong on
  those rows is held in place.
- F5 [crit]: falls with 10 kg corner load in turns (1-5 m/s) and stops; speed follows Kp one-for-one; wheels touch
  at 40 ms; standing drifts backward 38 cm / 30 s with noise; 23 falls in 300 leg kicks; vy = 0.

## Step 0. Measure before training (no GPU, half a day)
Run p2 @2160, s3d @2270 and m1 @2460 through the same compact gate, under BOTH braking laws, 0 and 30 ms:
12-seed dash, obstacle group (54), trunk push group incl. top speed, payload turn + stop grid (crit 3.1),
Kp 0.8 / 1.2, stand drift. Decision rule: the base is the fastest network whose flipped-law failures are of a kind
training can plausibly remove (contacts, falls), not one that needs its gait rebuilt.
My prior: m1 @2460, because +0.47 m/s is already banked in one network [F2] and its listed defects are
robustness items we intend to train anyway. Step 0 can overturn this.
Also in step 0: reproduce the trainer on the server (resume the base with learning rate 0 for a few updates and
confirm the logged speed / fall / contact statistics match the Mars logs in `runs/mars_lineage`).

## Step 1. One recovery stage ("r1"), TrackBCPPO from the chosen base
Changes, ranked by expected value:
1. Flipped braking law in the training actuator on most envs (keep ~25 % on the plateau law so the policy does not
   depend on either). Evidence F1. Theory: a policy cannot be robust to dynamics outside its training support;
   model the actuator you will be judged with (Hwangbo et al. 2019, Science Robotics, actuator modelling;
   Tan et al. 2018, arXiv 1804.10332; Shin et al. 2023 "Hound", arXiv 2312.17507, motor operating region in the
   simulator).
2. Self-contact ends the episode on every tile (`XT_B_TERM_ALL=1`). Evidence F3 + the contacts on obstacles.
   Theory: a hard termination is a constraint the policy cannot trade against speed, unlike a weighted penalty
   (Chane-Sane et al. 2024, "CaT: Constraints as Terminations", arXiv 2403.18765).
3. Release the BC hold where the parent is known to fail, keep it elsewhere: (a) rows within ~1.5 s after a push,
   (b) rows carrying a corner payload while turning or stopping, (c) sprint rows only for thigh and knee outputs
   when the flipped law is active. Evidence F4, F5. Theory: imitation labels are only valid where the teacher is
   competent on the visited states (Ross et al. 2011, DAgger); kickstarting keeps the teacher term only as a
   regulariser that RL can override (Schmitt et al. 2018, arXiv 1803.03835).
4. Pushes from any horizontal direction on the trunk, and make sure they land on sprint rows. Evidence: m1's
   top-speed side pushes [F2]; training is lateral-only [F3].
5. Leg Kp sampled 0.85-1.15 per episode (half the sprint envs nominal). Evidence: Kp sweep [crit 3.2]; standard
   dynamics randomisation (Peng et al. 2018, arXiv 1710.06537). Kept narrow because wide randomisation costs
   performance (Xie et al. 2021, "Dynamics randomization revisited", arXiv 2011.02404).
6. Standing rows: target the calibrated stance and zero wheel speed instead of the parent's (drifting) output.
   Evidence: [crit 3.6]; README section 5; review-meet advice.
Budget: 10-30 critic-only updates (the value function is wrong after a dynamics change), then 150-200 actor
updates at lr 2e-5, a checkpoint every 10, screened every 20 from update 40 with the step-0 gate.

## Step 2. Only if step 1 passes its gate
Leg kicks (one randomly chosen thigh / calf, 100-200 N) at 10 % of episodes; creep band 0.25-0.5 m/s.

## Not fixing
Sideways tracking, reverse beyond what exists, sprint yaw rate, exact track width, stacked bars + payload,
250 N on a calf (above hip torque capacity, crit 3.5). Proposal instead: declare honest command limits in
`deploy.yaml` (the review meet: commands outside the trained range are ignored).

## Promotion gate (all under the flipped law, 0 and 30 ms)
No fall / self-contact in 36 dashes; obstacles >= 51 of 54; trunk push group not below p2; payload turn + stop grid:
zero falls on the 10 kg cases; mean peak >= 6.3 m/s (>= p2 + 0.25) and held speed not below p2 at Kp 0.8-1.2;
wheels <= 40 rad/s; 35 % rule at the physics rate.
