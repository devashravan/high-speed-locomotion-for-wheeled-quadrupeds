# 236 — Objective 5: organiser's wheel change (actual max wheel speed 33-35 rad/s) with the smallest possible speed loss

Write `236_codex_plan.md`: your own plan, independent of Claude (who writes `236_claude_plan.md` in parallel); then we
debate (237) and write one plan for the team lead. Planning only: no code edits outside `collab\`, no launches, no git,
no ssh. Read anything under `D:\inter iit`. Team lead's words: "think properly the plan to implement this 33-35 change
with minimum loss in speed as minimum as possible".

## The announcement (organiser, Discord, 4 Dec 14:33)
"There's a hardware change. vary your max wheel speed (actual, not no load) between 33 rad/s and 35 rad/s.
incorporating this change should only take 500 iterations or so if done in the right way, just decrease the max speed
of the wheel per iteration by some amount".

## What it means in the starter kit (README section 5, `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`)
Two wheel speeds exist. `WHEEL_NO_LOAD_SPEED = 45` (zero-torque intercept of the DC curve 14 x (1 - w / 45) N.m;
`velocity_limit` in constants and deploy.yaml; wheel action clip +-45): unchanged. `WHEEL_MAX_SPEED = 40` ("the speed the
wheel actually reaches"): becomes 33-35. It is not in deploy.yaml; it exists only as the wheel joint damping in
`xmls/dhav1w.xml`, derived so free spin settles there: `damping = (14 x (1 - W / 45) - 0.2) / W` (frictionloss 0.2):
W 40 -> 0.0339, 35 -> 0.0832, 34 -> 0.0948, 33 -> 0.1071. Wheel loop: torque = 0.5 x (target - w), clipped by the DC
curve; wheel radius 0.086 m. Details: `collab/220_objectives_final.md` (bottom).

## Rules that bind
- Speed loss as small as possible, never budgeted (team lead: he still wants to push past 6.9 m/s later). Scoreboard
  speed = trunk peak vx in a 100 m dash at command 7; 100 m time also tracked.
- No kp / kd / actuator value changes in deploy.yaml. Torque <= 95 % of the DC envelope at every speed, wheels too;
  wheels at the limit "periodically OK, not sustained" (team lead, 1 Dec; today's reference: worst wheel's longest
  >= 98.5 % burst ~42 ms).
- Same-side wheel gap never closer than the parent's; no new failures in cells the parent passes; bars / step / mixed
  course count for nothing. Minimal randomisation (xTerra: too much hurts). No hardware: everything closes in sim.
- xTerra's own test list: flat + 15 / 25 deg slopes, declared command range swept (vx -1..7, vy +-0.5, wz +-1), peak
  per command, 2 pushes, 10 kg off-centre payload.

## Parent and pipeline
m22 @5342 (`collab/sub_m22/m22_5342`): blind policy, 50 Hz, 6-frame history (commands, gyro, gravity, joint pos, joint
vel incl. wheels, last action). Peak 6.90 m/s, 100 m 16.5 s. Sprint = near-flight trot; wheels in the sprint run at
~37 rad/s mean (peaks 42-43 right after front touchdowns), mean wheel torque +2.1 N.m (motoring); speed = wheel part
(37 x 0.086 = 3.2 m/s) + leg sweep (~3.7 m/s). Training recipe (copy stage, "TrackBCPPO"): PPO + copy term (lambda
1000) toward a rule teacher (a TorchScript wrapper around the parent), 310 updates, LR 2e-5, 4096 envs, on the training
machine; teacher labels can be restricted to row types; copy weight can be lowered per row type so PPO decides there.
Source copies: `collab/m18s/` (env cfg `phase4_arm21s_env_cfg_m23b.py`, `joint_bc_m22.py`). Experience: plain PPO steps
under a full-weight copy term barely move the policy; speed gains so far came from searched rule teachers (stride,
rear-thigh timing lead, top-speed boost, wheel target cap 41) distilled by the copy stage. Past pure-PPO fine-tunes
lost the gait and relearned it over ~1000 updates.

## Measurements so far (4 Dec, evaluator copy with `XT_WHEEL_W`; laptop, ONE seed, 100 m dash, command 7, 0 ms; the
12-seed table over all cells is running: `collab/obj5/zero5_m22.json`, `python collab/obj5/zero5.py report m22`)
Frozen m22:

| W | peak m/s | 100 m s | wheels at speed, mean rad/s | mean wheel torque N.m |
|---|---|---|---|---|
| 40 | 6.90 | 16.46 | 37.1 | +2.06 |
| 38 | 6.63 | 17.25 | 35.2 | +2.63 |
| 37 | 6.44 | 18.13 | 34.1 | +2.89 |
| 36 | 5.42 | 20.93 | 32.8 | +3.15 |
| 35 | 4.53 | 24.05 | 31.6 | +3.41 |
| 33 | 3.37 | 31.46 | 30.0 | +3.97 |

Launch trace at W 40 (`collab/obj4/det_runs/const3_s200`): wheels reach 33-35 rad/s at 1.5-1.75 s (2.2-2.8 m/s), then
the leg swing grows gradually with speed while the wheels stay at 35-37. Below W ~36 the wheels never reach the speed
at which the policy ramps its stride, so the run never fully engages.

Wrapper test, no training (`collab/obj5/weq.py`, "old wheel world"): show the parent wheel speeds x k, read the wheel
torque it meant (0.5 x (target - shown speed)), ask the real wheel for that torque plus the added loss c x w, repair the
wheel entries of last_action. At W 34 with k = 40 / 34, c = 0.0609: **peak 6.48 m/s, 100 m 17.37 s**, wheels 31.8 rad/s
mean, mean wheel torque +3.81 N.m (DC limit at 31.8 rad/s = 4.11), wheel gap 293 mm (m22 at W 40: 293). k = 1.10 and
1.05 (asking the stance wheels to run nearer the new max): 6.48 / 6.29, wheels stuck at 32.5 rad/s with the motor at its
limit, no gain. A plain speed-scale remap of observations and targets without the torque correction was worse than
frozen (2.9-4.0 m/s). So: the old gait can be recovered at ~0.42 m/s below today's peak without training; the wheel
part fell 3.19 -> 2.73 m/s and the leg sweep stayed ~3.7 m/s; the wheel motors now sit near their torque limit just to
overcome their own loss.

## What to write
1. The best route to a trained plain policy (no wrapper at deployment) that works for every W in 33-35 with the
   smallest loss of peak speed and 100 m time: curriculum (how W is lowered, per-iteration schedule, per-env
   randomisation), teacher or no teacher, where the copy term binds and where PPO is free, how many updates, what to
   do about the policy not knowing W.
2. Where the lost ~0.4 m/s can be won back: legs sweeping faster, letting stance wheels be dragged above their free
   speed (they then brake: at W 34 and 36 rad/s the net wheel torque is about -0.8 N.m), wheel torque share against the
   95 % rule, duty factor / flight share, launch (20 m time), anything else. Give the physics and an order to test.
3. Risks and gates: what must be measured before and after (cells, seeds, slopes, mid-speed command tracking where the
   switch from rolling to stepping moves down to ~2.6 m/s, payload, pushes, wheel torque rule, wheel gap), and stop rules.
4. Your view of the wrapper finding: use it as the teacher, as a warm start only, or not at all; and what you would
   ask the organiser (does the official evaluator's XML carry the new damping; one value or randomised per run).
Keep it concrete and short enough to act on; say what you are unsure about.
