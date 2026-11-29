# rl_ownfast: step-0 gate result and Claude's round-2 position (29 Nov 2026)

## Step-0 gate (eval_critic/run_gate.py; 80 cases per law; measured leg curve; training-level sensor noise;
## 6 noise seeds per dash; "held" = speed kept for 0.5 s; t100 = 100 m from standing)

| policy | law | dash 0+30 ms clean | Kp / 40 ms clean | obstacles | trunk pushes | 10 kg turn+stop+dash | peak 0 / 30 | held 0 / 30 | t100 0 / 30 (s) | held Kp0.8 / Kp1.2 (0 ms) | held at 40 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p2 @2160 | plateau | 12/12 | 3/5 | 18/18 | 17/17 | 8/17 | 6.05 / 6.01 | 5.98 / 5.91 | 17.95 / 17.93 | 5.25 / 6.33 | 5.55 |
| p2 @2160 | flip | 9/12 | 3/5 | 10/18 | 17/17 | 9/17 | 6.15 / 5.99 | 6.06 / 5.86 | 17.75 / 18.58 | 5.25 / 6.44 | 5.40 |
| s3d @2270 | plateau | 12/12 | 3/5 | 16/18 | 17/17 | 7/17 | 6.14 / 6.11 | 6.06 / 5.99 | 17.78 / 17.70 | 5.22 / 6.51 | 5.59 |
| s3d @2270 | flip | 10/12 | 3/5 | 8/18 | 17/17 | 8/17 | 6.19 / 6.06 | 6.10 / 5.93 | 17.66 / 18.67 | 5.22 / 6.57 | 5.31 |
| m1 @2460 | plateau | 12/12 | 4/5 | 14/18 | 17/17 | 8/17 | 6.52 / 6.42 | 6.12 / 5.89 | 17.60 / 18.21 | 4.77 / 6.88 | 5.45 |
| m1 @2460 | flip | 7/12 | 2/5 | 8/18 | 17/17 | 10/17 | 6.52 / 6.12 | 6.12 / 5.67 | 17.61 / 20.00 | 4.77 / 6.21 | 3.47 |

Other measurements from the same runs (dash seed 0):
- Closest same-side wheel centres, 0 / 30 ms, flip law: p2 287 / 175 mm, s3d 287 / 212 mm, m1 311 / 159 mm (contact at 172).
- Wheels above 40 rad/s at 30 ms: p2 30-36 % of the dash, s3d 21-32 %, m1 0-5 %.
- Forward-speed ripple (std in steady sprint) at 0 ms: p2 0.02-0.03, s3d 0.03, m1 0.12 m/s; m1's 6.52 "peak" is ripple on a 6.12 held speed.
- Launch: 0 -> 3 m/s in 1.0-1.1 s for all three; 3 -> 5.8 m/s takes a further 2.4-2.7 s (0 ms). At a 6.06 held speed
  the ideal 100 m is 16.5 s; 1.2-1.3 s of every dash is acceleration.
- Failures are the SAME cases for all three networks: (a) payload at a rear corner, turning toward the unloaded
  side at 2 and 4 m/s (4 of 4 fall); (b) payload at a front corner, stopping from 3 / 5 / 7 m/s (4-6 of 6 fall);
  (c) under the flipped law only: self-contact on 10 cm bars / steps / mixed / blocks and in 2-5 of 6 dashes at 30 ms.
- Every trunk push passes for all three, including top-speed side pushes, under both laws.

## Claude's round-2 position
1. Base: NOT m1. I withdraw my prior. Under the law that will be used, m1's held speed equals s3d's at 0 ms
   (6.12 vs 6.10) and is the worst at 30 ms (5.67, 100 m in 20.0 s), it has the most contacts (5 of 6 delayed
   dashes), the smallest delayed wheel gap (159 mm), the largest Kp sensitivity (4.77-6.88) and thigh duty at the
   35 % rule. Base = s3d @2270 (best held speed and delayed gap of the three under flip, posture limits kept) with
   p2 @2160 as the fallback if s3d's obstacle score under plateau (16/18 vs 18/18) is confirmed on more seeds.
2. Where "more speed" comes from, given no network holds more than ~6.1 m/s inside the rules:
   (a) not losing speed under delay: p2-family loses 0.15-0.2 m/s held and ~0.9 s over 100 m at 30 ms under flip;
       removing the contacts recovers it (this is speed on the real robot, which has delay);
   (b) the 100 m is timed from standing, and 1.2-1.3 s of it is acceleration; this is measured but nobody has
       targeted it. Proposal: do NOT change it in the recovery stage; measure what limits 3 -> 5.8 m/s (reward
       ramp `D2_RAMP_DEC`-style references, launch-dip posture terms, BC hold on 0.5 < vx < 5.5 rows) and treat it as
       the follow-up stage's single speed lever.
3. Recovery stage "r1" (one stage, screens at 40 and 60 actor updates), from the base, TrackBCPPO:
   - 100 % flipped braking law in the training actuator (conceded to Codex);
   - cross-leg contact terminates on every tile (`XT_B_TERM_ALL=1`), and same-leg calf-hip contact gets coverage;
   - BC anchor = the ORIGINAL base on protected rows; per-output ramped relaxation (thigh and knee only, hips and
     wheels held, never to zero) on: sprint rows, obstacle-tile rows, loaded turn rows, and stop rows for the first
     ~2 s after the command drops (the standing anchor must not switch on at full weight while the robot is still
     at speed);
   - paired exposure: a quota of resets with 10 kg at a corner AND a turn or stop command (so both the exposure and
     the hold explanation are covered in one run; attribution comes from the per-row instrumentation Codex asked for);
   - leg Kp 0.85-1.15 per episode, half of sprint resets nominal;
   - standing rows: calibrated stance + zero wheel speed target.
   NOT in r1: knee hinge, leg kicks, push-direction changes (trunk pushes already pass 17/17), launch changes.
4. Promotion gate = this step-0 gate on more seeds, under flip, both delays: zero dash contacts; obstacles >= 16/18;
   pushes 17/17; payload group >= 14/17 with no fall on the turn cells; held speed >= base at 0 ms and >= base + 0.1
   at 30 ms; t100 not worse than base at 0 ms and at least 0.5 s better at 30 ms; wheels <= 40 rad/s and <= 35 % duty.
