# 239 — Review the gait-optimisation reading round: your ratings and opinions

Write `239_codex_reply.md`. Read-only review: no code edits outside `collab\`, no launches, no git, no ssh. Web search
allowed if you want to check a source.

## What to read
1. The team document (copy): `D:\inter iit\collab\obj5\paper\Gait_Optimization_Papers.md`. Chapters so far: Paper 1
   (BP2 Huygens coupled pendulum, arXiv 2609.13290), tool chapter T1 (CasADi), Paper 2 (BP2 control: refined actuator
   model + adaptive command scheduling, arXiv 2609.13289), then "Reading round, 4 Dec" (ranking of all 18 shortlisted
   sources), and the top 5 as Papers 3-7: KAIST Hound (2312.17507), DIAL-MPC (2409.15610), Bogdanovic/Khadiv/Righetti
   (2107.06629), swing-leg retraction (Karssen et al. 2011/2015, Seyfarth et al. 2003), Walk These Ways (2212.03238).
2. The per-source notes for all 18 (the 13 not written into the document too): `D:\inter iit\collab\obj5\paper\notes\*.md`.
3. Context on where we are: `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\obj5_wheel_limit_plan.md`
   (objective 5: organiser's new wheel, actual max 33-35 rad/s), and your own rounds 236-238 in `collab\`.

## Current state in one paragraph
m22 @5342 (6.9 m/s, 16.5 s on the old wheel) stops running under the new wheel (3.3-4.5 m/s). Pure-RL arm m24p (500
updates, wheel lowered gradually) did not learn to run (3.4-4.7 m/s). Teacher g1 (`collab/obj5/gsat.py`: raise the wheel
speed shown to m22 only when the wheels are maxed out, not gaining and the command is far above rolling speed; team lead's
"legs fill what the wheels cannot give") on 12 seeds: 6.37-6.53 m/s at W 33-35, 6.21 at held-out W 31 (no cliff),
slopes better than m22 on the old wheel, commands 2-4 track, but 10 cm blocks 1/4/7 of 12 failures at W 35/34/33
(timeouts and stalls: the maxed-out signal also fires while pushing over blocks). m25 (teacher g1 only on flat unloaded
straight rows, m22 on obstacle/rough/loaded rows, folded policy on turn rows, new wheel in training) finished training,
evaluation running. Measured on m22's sprint: knees at their torque limit 63-75 % of the push, rear thighs ~12 %; legs
absorb ~620 W at touchdown vs ~380 W positive. Equations model: level-trunk trot ceiling ~8.1-8.2 m/s with the new wheel.

## What to answer
A. Your own rating 1-10 of each of the 18 sources for OUR problem (speed + stability on this wheeled robot, blind
   policy, fixed gains, copy-stage pipeline), in one table with a one-line reason each. Say where you disagree with the
   readers' scores and why.
B. Your top 5, in order. Same as ours or different? Argue.
C. For each of the top 5 chapters in the document: is the transfer to DHAV-Hy correct? Point out errors, missing
   pieces, wrong assumptions, or risks the chapter missed (be specific, cite section numbers).
D. The single experiment you would run first from this reading round, given that m25 is being evaluated now, with its
   cost, its success criterion and its stop rule.
E. Anything important for gait speed/stability that the 18 sources and the earlier chapters do not cover.
Keep it concrete; say what you are unsure about.
