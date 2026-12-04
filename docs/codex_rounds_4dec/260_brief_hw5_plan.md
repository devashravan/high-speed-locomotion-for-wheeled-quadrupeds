# 260 — plan: get xTerra's REAL DHAV-Hy running stably at 5 m/s+ with our policy (your own plan, then critique mine)

Write `D:\inter iit\collab\260_codex_reply.md` EARLY in the turn and keep appending. Planning only: no evaluator runs,
no training, no installs.

## The new goal (team lead, 4 Dec ~22:40)
"okay for now stop working on speed". The xTerra POC said: "any team who manages to get the real hardware running
stably at 5m/s+ will get direct intern". We have NO robot: xTerra runs our exported policy on theirs (deploy.yaml and
gains fixed: kp 40 / kd 1, 50 Hz, fixed observation list, blind, 6-frame history). Sim is the only tool we have.

## Read
- My draft: `D:\inter iit\collab\260_claude_plan_hw5.md` (facts, unknowns, steps) — read AFTER writing your own section A.
- Current best: `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs\m36b_6997\README.md`.
- Objective-4 sim2real plan and results: `...\plans\obj4_sim2real_plan.md`; drift-delay fix plan `D:\inter iit\collab\235_drift_fix_plan_final.md`
  and the 4 Dec AUTOPILOT_LOG entries on m22 / m23 / m23b / lag probe / detector rule (`D:\inter iit\collab\AUTOPILOT_LOG.md`).
- xTerra's own words: `D:\inter iit\collab\XTERRA_REVIEW_MEET.md`, `XTERRA_FEEDBACK_30NOV.md`, `XTERRA_QUESTIONS_27NOV.md`.
- Tools: `D:\inter iit\collab\obj4\sweep4.py`, `patch_obj4_eval.py`, `detrule.py`; `D:\inter iit\collab\obj5\zero5.py`,
  `rt_rules.py`, `gait_audit.py`, `gap_audit.py`.

## What I want
A. Your OWN step-by-step plan (before reading mine): what "stable at 5 m/s+ on the real robot" means in simulation
   terms, which real-world errors to cover and with what ranges, how to find margins, what to fix and how (wrapper /
   command governor / distillation / training), gates and stop rules, and what to ask xTerra first.
B. Critique my draft: wrong, missing, over-claimed; is "m36b at a lower command" the right base or should a dedicated
   5-5.5 m/s hardware-mode policy be trained?
C. The 3-5 real-world effects most likely to break a blind wheeled-legged policy at 5 m/s that our current evaluator
   does NOT model, and the cheapest way to model each in MuJoCo (cite literature you know well; mark inferences).
D. Concrete thresholds: which margins (torque, joint speed, delay, friction, mass, gap, pitch) count as "enough" here.
Be concrete and short; every number from the files or marked as your estimate.
