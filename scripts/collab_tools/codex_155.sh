#!/usr/bin/env bash
# Codex 155 (28 Nov ~04:55): the team lead's overnight brief (yaw, then SPEED inside motor limits). My draft plan -> Codex
# attacks it and adds its own; we converge on one phased plan he approves before sleeping. astra high, same thread.
cd "D:/inter iit/collab"
cat > /tmp/claude_155_prompt.txt <<'EOF'
New brief from the team lead (28 Nov ~04:45, he approves a plan and then sleeps; we work all night; submission in ~1.5 days). His words, condensed:
 1) "fix this yaw thing without sacrificing any speed or stability"
 2) "SPEED - but without hitting the limits of the motors". His criterion (he says he is inexperienced in hardware and wants us to argue what is correct): requested torque above 95 % of the limit for at most 35 % of the run per motor; above 98.5 % essentially never (only rarely when absolutely needed); wheels never above 40 rad/s. "Think from the company's point of view: why would you want a policy that runs your robot on the motor limits." Use the Discord motor equation in his eval script (Desktop eval_policy_dhav1w.py + eval_hs_dhav1w.sh), study the torque-omega curves and every other plot it makes, save plots per model under one master folder on the Desktop, analyse in depth - both of us.
 3) After compliance the speed will fall; he wants peak "preferably above 6.2, at least above 6.0", no upper cap. His idea: find which motors are under-used and coordinate them in the mechanically most efficient way. Also: search literature (any robot type), think ourselves.
 4) Teammate's a10_200.zip "reaches 6.2 without hitting limits but is bad on uneven terrain": verify, check posture, see if it is useful as a teacher.
 5) "WHATEVER we do: stability, obstacles, payloads, stance must not be compromised." Involve Codex in full force.

Facts I have (files in this folder unless noted):
 - His eval script is byte-for-byte the 26 Nov one; our runnable copy is evalhs/ (adds over95_req_frac, u_req_p99, run98 columns; evalhs/scripts/_actuator.py has `--leg-curve measured` = the judge's Discord dyno law tau = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2), knee x2 torque / half speed, braking at the plateau; wheels = deploy.yaml line 14 N m, no-load 45). His .sh does not pass --leg-curve, so as shipped it uses the linear line; evalhs/run_hs.sh passes measured. On Mars: ~/claude_stab/evalhs.
 - a10_200.zip has the same SHA-256 as the one I tested on 27 Nov: peak 6.29 / held 6.14 on its 5.8 cap, 50-frame-history actor, rides the knee stop 26 % of the dash, flight 33-39 %, uneven 8 cm 4/6 self-contact, mixed course 3 falls + 6/6 self-contact, obstacle wheel-centre 108 mm, excellent push recovery. Its torque-limit shares were never measured.
 - 26 Nov torque campaign (other lineage, Robust3-clone based): wheel velocity-PD (kd 0.5) asks 1.6x the limit whenever the target sits near 45; a state-dependent wheel projection + distillation fixed wheels (>= 95 % only 1-5 %) at -0.5 m/s there, -0.12 on YS3; fixed-weight torque costs always traded speed (legs ~35-38 % only at ~6.0); a naive 95 % action governor dropped everything to 4.75 m/s (targets far past the state are how the policy holds torque through a 20 ms tick); scripted rear-thigh push +0.07 m/s; power at command 6 on YS3: wheels 312 W, calves 182 W, thighs 40 W, hips 4 W, while thigh torque RMS is 0.55 of peak (it carries load at low speed); measured hip/thigh motor peak power ~420 W each.
 - Base d2g @1528 (YS3 lineage): peak 6.148 / 6.171, battery 87 / 85 / 85 of 93; its limit shares are NOT measured yet. YS3 itself: wheels >= 95 % ~100 % of the time at 5-6 m/s, calf 7-25 %.
 - Tonight's wrappers on 1528: hips out costs 0.1 m/s per 30 mm of track; front wheels forward 30 mm costs 0.2; rear wheels back 30 mm gives 6.178 at 0 ms (+21 mm wheel distance) but 5.903 at 30 ms. Every PPO run from the YS3 family topped out near 6.0-6.15.
 - Physics: wheel at 40 rad/s = 3.44 m/s rim; everything above must come from the stance leg sweeping back (6.2 m/s needs 2.76 m/s of sweep at the axle). d6b (yaw) is training now.

MY DRAFT PLAN - attack it, then give yours:
 P0 AUDIT (no training, ~1 h, starts now): his eval with the Discord law on legs for 1528, a10_200, a1e_919, Robust3-1000 and any 26 Nov sprint candidates still on Mars; forward sweep 1-7 + the 100 m dash; per joint and command: share requested >= 95 %, >= 98.5 %, longest run, wheel |w| max and share > 40 rad/s, torque RMS / plateau (heat), mean positive mechanical power and its share of the motor's available power at that speed (the "under-used motor" map, stance vs swing). All plots to Desktop\torque_study\<model>\, one summary table. a10_200 also through our posture / gap / obstacle screens.
 P1 YAW: screen d6b by the rules of your 154; adopt only if it passes dash, gap, posture, battery; else park and keep 1528.
 P2 PRICE LIST (no training, 30 min): on the base, wrappers that enforce (a) wheel request <= 98 % of its line and |w| <= 40, (b) leg requests <= 98 %, (c) both; peak, held speed, shares at 0 / 30 ms. Tells us what compliance costs before any training.
 P3 COMPLIANT BASE (training): PPO from the base, sprint rows opened, with the criterion as a BUDGET not a fixed cost: Lagrange multipliers per joint group driven toward share(>= 95 %) <= 30 % and share(>= 98.5 %) <= 1 % and wheel |w| <= 40, so compliance beyond the budget is never paid for; stance floors (track, same-side distance >= base); all non-sprint holds kept. 250 updates, then gates.
 P4 SPEED under that budget, one lever per run (150-250 updates each, ~10 runs possible tonight), ranked: (1) speed pressure at commands 6-7.5 with the budget active (command 7 only reaches 6.06 today); (2) move stance work from the speed-limited knee (2:1, corner 4.95 rad/s) to the thigh (corner 9.9 rad/s, 420 W peak, 40 W used): reward stance sweep by the thigh / stride length, seeded by the rear-thigh push and rear-wheels-back wrappers; (3) a10_200 as sprint teacher if P0 shows it is compliant (relabelled BC + DAgger into our 6-frame actor, with our knee guard); (4) Robust3 x0.85 thigh-stride donor; gallop / bound = not in 1.5 days.
 P5 FULL GATE + PACKAGE: battery x3 noise seeds, obstacles, payload bars, pushes, latency 0-30 ms, posture, wheel gaps vs parent, torque audit, zip. Base stays 1528 unless a candidate passes everything.
 Priority if goals collide (my reading of him): stability / obstacles / payload / stance > motor limits > peak >= 6.0 > peak >= 6.2.

Write D:\inter iit\collab\155_codex_reply.md, under 700 words:
 (1) Is his 95 % / 35 % / 98.5 % / 40 rad/s criterion the right one from the motor maker's view? What would you gate on instead or in addition (thermal RMS vs continuous rating, saturation = lost control authority, impact peaks, wheel overspeed)? Give final numeric gates and say on which torque (requested at physics rate vs applied) and which window (steady sprint, dash incl. launch, all battery scenarios).
 (2) Attack P0-P5: wrong order, missing step, wasted step. Is the Lagrangian budget the right tool here versus CaT-style terminations or a projection wrapper + distillation? Smallest implementation in our TrackBCPPO / reward stack.
 (3) Your own ranked list of speed levers under the budget (be concrete: which reward / teacher / command change, expected gain, risk to stability). Include anything you think I am missing.
 (4) The overnight decision tree: stop rules per phase, what must be true to promote a checkpoint to base, and what we hand the team lead in the morning in the worst case.
Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_155_prompt.txt > 155_codex_run.log 2>&1
echo "codex exit $?" >> 155_codex_run.log
tail -2 155_codex_run.log
python codex_usage.py 2>&1 | tail -2
