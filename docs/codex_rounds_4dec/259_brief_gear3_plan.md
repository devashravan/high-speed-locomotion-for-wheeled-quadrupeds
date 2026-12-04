# 259 — "gear 3" faster gait for DHAV-Hy: your own step-by-step plan, then critique the research report

Write `D:\inter iit\collab\259_codex_reply.md` EARLY in the turn and keep appending. Planning only: no evaluator runs,
no training, no installs. The team lead wants Claude's and your plan side by side, then one merged final plan.

## The team lead's request (4 Dec evening, his words condensed)
- "i dont want the robo to fly that much / is there some other gait that can turn on when we want to go to speeds above
  the current peak speed / like when the speed is no longer increasing but cap allows more headroom then robo switches
  to a faster gait?"
- "if bounding has nose dive thats the design of bound gait so there it would still be acceptable but not in trotting"
- "producing teacher or training purely by rewards whatever is optimal", "dont hallucinate", "dont ignore worthy ideas
  that are worth a shot", "what about those optimal gait libraries we found yesterday", "make a final plan step by step".

## Read these (all on disk)
1. The research report: `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\reports\Fast gait options for DHAV Hy.md`
   (ranked options 0-9, distillation recipe, literature gaps). Its notes: `...\research_notes\Fast gait options for DHAV Hy\`
   (00_robot_context.md, own_measurements_4dec.md = m36b vs Robust3 gait audit, robot_fast_gaits.md,
   gait_induction_methods.md, animal_gait_mechanics.md, wheeled_legged_fast_gaits.md).
2. The libraries / tools read in full on 4 Dec (the "optimal gait libraries"): `C:\Users\acer\Desktop\Gait_Optimization_Papers.md`
   sections "Reading round, 4 Dec" (ranking table), "Paper 4 DIAL-MPC" (incl. the 2-day plan and the DIAL gate you set in
   round 240), "Codex review (239)", "Merged top 5"; per-source notes in `D:\inter iit\collab\obj5\paper\notes\`
   (dial_mpc.md, crocoddyl_aligator.md, mjpc.md, wheeled_wbmpc_ocs2.md, horizon_centauro.md, opt2skill.md, ci_collocation.md,
   bogdanovic.md, cheetah2_bounding.md, hound.md). New code found today by the gait researchers (cited in the report):
   MIT Cheetah-Software convex MPC gait table, the IRRL (BlackPanther) repo, TOWR, "16 Ways to Gallop" (TO on an A1 model:
   no-flight gallop to 5.5 m/s, ~10 deg pitch).
3. The current speed-push plan (approved steps 1-2, step 2 not started): `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\speed_push_m36b_plan.md`
   (from your round 258). Step 1 baseline is done: `D:\inter iit\collab\obj5\zero5_sp_m36b.json`.
4. Existing rig tools: `D:\inter iit\collab\obj5\gait_audit.py` (physics-rate gait audit), the old hold_gait.py /
   hold_robust.py (scripted trot pattern + 15-gain IMU feedback, held 6.45-6.81 m/s for 30-60 s on the full 3D robot,
   old 40 rad/s wheel; find them under `D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\analysis\speed_limit\`),
   pwrap.py / x6qteach.py / rbias.py teachers, m36_setup.sh distillation.

## Facts to keep straight (from own_measurements_4dec.md)
- m36b @6997, W 34, command 7: mean 6.24, peak 6.40 (x1.025), stride 245 ms (4.08 Hz), 11 % airborne, duty ~0.38-0.39,
  touchdown phases vs FL: FR 0.50, RL 0.68, RR 0.19 (same-side separation ~0.31, hind phases approximate), front sweep
  2.8 m/s, hind thigh range only 0.36 rad, net horizontal force ~0. Knee at >= 95 % ~35 % of the dash, mostly in swing.
  Same-side wheel centre gap min 281-286 mm (36 seeds), wheel diameter 172 mm.
- Robust3 (flying trot) at W 34: mean 6.47, peak 7.46 (x1.153), 53 % airborne, front thigh at limit 65-69 %, hind
  wheels 94-97 %, falls 5/12, self-contacts 11/12. Rejected by the team lead (too much flight).
- Leaderboard Vmax = trunk instantaneous peak. Other teams 7.2-8.2. Our submitted m22 got 4.88 there.

## What I want from you
A. Your OWN step-by-step plan (before reading my ranking too closely): which gait / parameter space to search, how
   (rig + CMA-ES, DIAL-MPC, Crocoddyl / Aligator TO, MJPC, pure reward, AMP...), how to turn it into a teacher for the
   clock-free 50 Hz student, the switch design (when gear 3 engages, how to morph), gates and stop rules for each step,
   time per step, what runs on the laptop vs Mars.
B. Critique the report's ranking (0 audit -> 1 splayed trot -> 2 short-lag paired gait -> 3 low-flight bound -> ...):
   what is wrong, missing, or over-claimed; check its arithmetic (same-side separation table, chi = 1.11, the 1.72 m stride
   at 4.08 Hz for 7 m/s).
C. The libraries: for EACH of DIAL-MPC, Crocoddyl/Aligator, MJPC, OCS2, Horizon/CasADi, TOWR, Cheetah-Software cMPC,
   IRRL repo: concrete role in this plan (pattern source / teacher generator / feasibility check / none), cost in days,
   and the stop rule. Is the 240 DIAL gate still right for a NEW gait search (not just a faster trot)?
D. How this plan relates to speed-push steps 2-8 (four teachers on m36b): run in parallel, before, after, or replace?
E. Where the two of us cannot know without a measurement, say which measurement decides it.

Be concrete and short. Every number must come from the files above; mark your own inferences.
