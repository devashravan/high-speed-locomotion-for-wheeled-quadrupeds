# rl_ownfast iteration 2 ("r2"): Claude's plan, round 1 (30 Nov 2026)

Owner's direction after watching r1b @89:
1. At zero command the robot must return to the calibrated stance ("retract") AND not creep.
2. Do not work on braking with the maximum COM-shift payload.
3. Work on low-speed tracking, and push the peak speed higher while keeping the robustness.

## Measured facts (flipped law, sensor noise on; eval_critic/run_gate.py)
- Standing 30 s, joint offset from default_joint_pos (rad), mean over the last 20 s:
  | policy | front thigh | rear thigh | front knee | rear knee | leg rms | height | creep 30 s |
  |---|---|---|---|---|---|---|---|
  | p2 @2160 | -0.069 | -0.018 | -0.102 | +0.101 | 0.070 | 0.429 | 0.71 m |
  | r1b @89  | -0.094 | +0.153 | -0.196 | +0.268 | 0.155 | 0.413 | 0.49 m |
  r1b fixed the wheels but its stance got worse (front knees more bent, rear knees straighter: what the owner saw).
  Cause: the only stance cost in the env (`a20c_stand_pose` / `a20c_stand_height`, phase4_arm20a_env_cfg.py:368-385)
  is active only in the pre-dash stand window of flat unloaded dash envs (`_standing`); every other zero-command row
  is held only by BC to the parent's legs, which PPO bent while learning to stop the wheels.
- Low-speed tracking (flat, steady mean): command 0.25 -> 0.00, 0.5 -> 0.23, 1 -> 0.80-0.83, 1.5 -> 1.31, 2 -> 1.92;
  reverse -0.5 -> -0.19, -1 -> -0.40 (critique). Team finding (KNOWN_LIMITATIONS 2.2): the wheels are asked for less
  than the command. In r1 / r1b every clean row with 0.5 < vx < 5.5 is BC-held to p2 at weight 1 on all outputs
  ("band"), so the wheels cannot learn to ask for more.
- Speed: held 6.06 m/s at 0 ms, 6.11-6.12 at 15-20 ms (wheels above 40 rad/s 16-21 % of the dash), 5.94 at 30 ms.
  Sprint rows held to p2 at weight 1 on hips / wheels, 0.35 on thigh / knee: no change in held speed through r1b.
  Repo evidence on speed levers: s3 rear-knee fold teachers +0.05 to +0.12 m/s peak (CHANGES.md 29 Nov); the team's
  speed plan (speed_final_plan.md part C.8) names "release the sprint hold" as the one untested training lever;
  m1 @2460 (6.12 held, 6.52 peak) loses robustness under delay (gate).

## Proposal (start from r1b @89: it already has the flipped law, delays, contact termination)
A. Stance at zero command (owner item 1)
   - New reward on EVERY zero-command row outside the moving-stop window: `stand_pose_cost` on MEASURED leg joint
     positions vs default (the existing function) + `stand_height_cost`, + wheel-speed cost. Measured-joint cost lets
     the policy add load-dependent offsets (the r1 lesson: an action-0 label removed load compensation).
     Evidence: review meet ("a simple joint-position penalty to hold it"), README section 5.
   - Stand rows: leg BC weight 1 -> 0.1 (so the reward can move the legs), wheel labels 0 (kept).
   - Success: leg rms offset <= 0.04 rad unloaded, creep <= 0.1 m / 30 s with noise, 10 kg corner standing roll not
     worse than p2 (5-7 deg).
B. Low-speed tracking (owner item 3)
   - Band rows with |cx| < 2.0 (and all reverse rows): wheel BC weight -> 0.1, thigh / knee -> 0.35; the D cohort's
     creep / reverse kinds get a larger share (mix 0.15 / 0.10 -> 0.25 / 0.20). The tracking terms d_track / d_lin
     already exist (sigma 0.25).
   - Success: |error| <= 0.15 m/s at commands 0.25, 0.5, 1, 1.5, -0.5, -1; no regression at 2-5.
C. Peak speed with robustness (owner item 3)
   - Option C1 (default): release the sprint hold further on sprint rows (thigh / knee 0.35 -> 0.1, hips and wheels
     1 -> 0.35) and add a wheel-overspeed hinge above 40 rad/s on all rows (the 15-20 ms "speed" is partly overspeed).
   - Option C2: distil the s3 rear-knee-fold teacher on straight sprint rows (+0.05-0.12 m/s peak in the repo).
   - Option C3: command scheduling near the body speed on sprint rows (paper arXiv 2609.13289; team audit says the
     sprint is not command-limited, so low expectation).
   - Success: held speed at 15-20 ms >= 6.2 m/s with wheels > 40 rad/s <= 5 % of the dash, no new contacts, obstacles
     and pushes not below r1b.
D. Not doing: braking with maximum COM-shift payload (owner), sideways tracking, leg kicks.
E. Logging owed from iteration 1: per-row termination cause (fall / contact / timeout) by row class, so the next
   screen can attribute failures.
Budget: one stage, 10 critic + 80 actor updates from r1b @89, screens at 40 / 60 actor updates on the server.
