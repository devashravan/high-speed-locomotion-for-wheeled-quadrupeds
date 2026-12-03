# 218 — Brief for an INDEPENDENT proposal: group and order the team lead's 9 improvement items

Write `218_codex_plan.md` (this folder). Planning only: no code, no launches, and **no fix methodology** for any item
(the team lead: "dont yet decide the methodology for each fix, we will focus on one thing at a time"). Claude writes
its own proposal in parallel (`218_claude_plan.md`); afterwards each reads the other's and we converge on one list.

## The task (the team lead's words)
"Before we work further on trying to boost any flat dash speed, following are the improvements I want to make.
Divide all these objectives into sections, and if some objectives can be combined into one then do that, and decide
the optimal order in which they should be fixed. Don't yet decide the methodology. First discuss and decide together
the optimal number of objectives (if anything needs to be divided or clubbed) and their order. Then we go one by one."

## The items (verbatim, numbering his)
0. xTerra's extra remark on stability, might be good if possible to achieve: hip side joint at 0 for better stability.
1. sim2real (more important than sim2sim) and sim2sim papers implement.
2. COT optimisation without sacrificing speed (in hardware, COT calculated by battery power). According to xTerra:
   widening of hips might increase COT so look after that; wheels under front of the body may also decrease COT.
3. Check for erratic movements and fix if any.
4. Different terrains faster speed.
5. Domain randomization of friction with payload 10 kg position randomisations.
6. Domain randomization of friction with yaw (more stress on yaw with high friction).
7. Self contact in latency continuously fluctuating between 0 to 20 ms.
8. Payload with reverse (-1 0 0); in general dash speed with payload.

## Facts that bear on grouping and order (measured; m17a @4415 = current submission)
- Training: 57 stages; late stages are copy stages (PPO + copy term λ 1000 toward a rule teacher, 310 updates,
  ~40 min). Training randomisations already include pushes, latency sampling, payload rows, friction ranges (see
  `final-submission/configs/57_m17a/env.yaml`). Hard rules: no gain / actuator changes in deploy.yaml; leg torque
  <= 95 % of the DC limit; wheel target <= ~41 rad/s; same-side wheel gap never below the parent's; posture rules.
- Hip side (abduction) joint, flat, m17a, mean of the last 4 s (deg, FL / FR / RL / RR): command 1 m/s
  +1.2 / -1.4 / -0.6 / +0.6; 4 m/s -2.9 / +3.0 / -2.4 / +2.2; 7 m/s -0.8 / +1.1 / -0.6 / +0.6 (abs max 6.7);
  turn in place (0,0,1) -8.1 / -5.9 / -0.9 / -0.4 (max 12.2); sideways (0,0.5,0) -5.8 / -10.6 / -2.8 / -14.8 (max 24.4).
  Earlier finding: at friction 0.4 the policy splays the hips 6-7 deg outward at the dash start.
- CoT (evaluator, mechanical, flat): 0.27 at 1 m/s, 0.48 at 4, 0.81 at 7, 2.6 turning in place. Hardware CoT will be
  battery power (electrical), not available in sim directly.
- Erratic movement: organiser's metric mean_action_std < 0.3 (ours 0.237); action rate 0.07 (1 m/s) -> 0.70 (7 m/s).
- Terrains: 100 m at command 7 on 25 field grounds takes 16.5-23.5 s (flat 16.6); long grass, farm field, wood chips
  are 22.7-23.5 s; m17a lost 0.5-2.9 s vs its parent on soft grounds. Slopes: 15 / 25 deg climbing 2.3 / 1.5 m/s
  (a slope teacher is being finalised now, separate work).
- Payload: battery 10 kg cases pass 21/21 in straight dashes; 10 kg at command 7 holds 5.56 m/s (unloaded 6.73);
  earlier: spinning on the spot with the corner COM shift (+7, +7, +14 cm) made m14 / m15 FALL; blocks with 10 kg fall
  in most runs for every model. Reverse with payload not measured.
- Latency: 0 / 10 / 20 ms fixed are clean in the 36-seed dash; 30 ms gives self-contacts (22/36); a latency that
  changes during the run (0-20 ms) has not been tested.
- Friction: low-friction battery cases (mu 0.3 / 0.5, patches, split ice) fail with self-contacts in 4-6 of 10 runs
  per seed; yaw at high friction not tested specifically.
- Sim-to-sim: our evaluator (MuJoCo) differs from training (MuJoCo-Warp in mjlab); xTerra scores in their own sim.
  No hardware yet.

## What to produce
1. Your grouping: how many objectives, which items go together, which item (if any) must be split, with one line of
   reason each (shared root cause, shared training change, shared measurement, or conflict).
2. Your order, with the reason for each position (dependencies: what must come first because later work would be
   redone otherwise; what is cheapest to measure; what xTerra scores; risk to the current model).
3. For each objective: what "done" means in measurable terms (a gate or metric, not a method), and the baseline
   measurement that should open it.
4. Anything in the list you would challenge (an item that conflicts with another, or with the hard rules).
