#!/usr/bin/env bash
# Codex brief 150 (28 Nov): independent plan for D.5 and D.6 on gpt-6.2-astra high (the team lead's instruction).
cd "D:/inter iit/collab"
cat > /tmp/claude_150_prompt.txt <<'EOF'
You are back after two days. Read first: LEFT_FOR_LATER.md (top + "D.5 / D.6"), OBJECTIVE_D_REPORT.md (table for d2g @1528), tools/d17_gait.txt (NEW, contact-force gait table), tools/d5_full_d2g.txt lines 506-560 (posture rows), tools/patch_objd2.py (the D2 training task: TrackBCPPO = PPO + command-gated BC holds), mars_src_d2/tasks/velocity/config/dhav1w/phase4_arm21y_env_cfg.py (step bonus / scrub cost machinery), tools/hip_wrap.py (no-training hip teacher).

Situation: submission in 2 days. Base policy = d2g @1528 (peak 6.148 / 6.171 m/s at 0 / 30 ms, noisy battery 87 / 85 / 85 of 93). Hard rules: peak >= 6.15; wheels never closer than the parent (dash min same-side wheel-centre distance 262.0 mm, obstacle 169.1); no kp/kd change; one policy (360 obs -> 16 actions); posture not worse; facts only. One Mars GPU: a 4096-env update = 5 s, 160 updates = 15 min; the evaluator screens take 10-25 min each.

the team lead's two sub-objectives before the speed phase, his words:
D.5 "fix the wheels gap and tuck ins - even in 100m dash its wheels are closer than wanted"
D.6 "yaw i still dont like it - it just tries to force its way to form a circle. let it chill, like in normal dash it moves in chill way, lift feet put foot on ground, take proper strides - thats how it should yaw. not exact proper only stepping like in 0 0 1 case, but it should perform its normal gait while trying to turn, the one it follows in straight path"

Measured facts (do not take my word, check the files):
D.5, dash at command 7, 12 seeds (d5_full_d2g.txt row F__lat0 d2g013509_1528): tracks front / rear 335 / 333 mm (standing 395), hips -4.8 / -5.5 deg (inward), front / rear wheel 78 / 158 mm behind the thigh joint, same-side fore-aft spacing median 362 / p5 282 mm (standing 537), min same-side wheel-centre distance 262.0. Same as b1d_1076 because every D run held the straight sprint (command >= 5.5) to frozen 1076 at BC weight 1. a1e_919 in the same dash: tracks 377 / 356, hips -1.4 / -3.7, front wheel -42, min distance 254.8, median speed 6.04. Earlier (25 Nov, policy W2A): hip_wrap rear k 0.75 widened the rear track 276 -> 355 mm at 5.82 vs 5.97 m/s, 0 falls.
D.6, contact forces (d17_gait.txt, wheel "in the air" = |Fz| < 10 N, lift = >= 60 ms):
 - straight 1-4 m/s: no lifting (0 lifts/s). Straight 5 / 6 / 7: all four lift, 4.0-4.2 lifts/s, swing 120-160 ms, clearance front 32-63 / rear 11-41 mm, scrub 0.06-0.11 m/s.
 - turn wz 0.5 at 5 / 6 / 7: all four still lift ~4/s, but the loaded wheels scrub sideways 0.27-0.29 / 0.22-0.53 / 0.19-0.44 m/s and speed falls to 4.3 / 5.0 / 5.1.
 - turn wz 0.5 at 2 / 3 / 4: essentially no lifts (0-1.1/s on one wheel), scrub 0.04-0.19. wz 1 at 2 / 4: fronts 2-4 lifts/s (5-14 mm), rears ~0, scrub 0.19-0.30.
 - 1 m/s wz 0.5: shuffles 1.8-3.0/s, swing 80-100 ms, clearance 3-8 mm. In place wz 1: 2.2-2.3 lifts/s, swing 180-230 ms, clearance 35-72 mm, scrub 0.04-0.14.
 - In the D2 task the gentle-turn rows (vx 0-4.5, |wz| >= 0.3) are BC-held to a1e_919's action (weight XT_D2_WTURN), i.e. today's turn IS 919's sliding turn. The wheels cannot steer; a rolling loaded wheel at offset x scrubs at wz * x (0.11-0.15 m/s at wz 0.5) unless the leg sweeps sideways in stance or the wheel is lifted.
History: reward-only RL never learnt to step in place (Arm21Y, 26 Nov); it needed a scripted stepping teacher + phase-synced DAgger. Relabelled-BC distillation (W2A) and command-gated BC holds (D2) are the two things that worked reliably.

Write D:\inter iit\collab\150_codex_reply.md, under 550 words, YOUR OWN plan (I will send mine after, then we argue):
(1) D.5: measurable targets for the dash; the lever you would pull first and why (hip-free sprint hold + track cost, action-offset teacher = frozen 1076 + hip offset distilled by the existing hold, 919 as hip teacher, reward only); the no-training check that must come first; risk to peak and to the 262.0 mm rule; stop rule.
(2) D.6: say what "normal gait while turning" can physically mean for this robot at 1-4 m/s (where the straight gait rolls) and at 5-7 m/s (where it already trots but scrubs); targets per speed band; smallest experiment that can succeed inside ~4 h of Mars time (terms to reuse from phase4_arm21y_env_cfg.py, what to do with the 919 turn hold); what would make you say "not achievable in 2 days, park it".
(3) Order and time budget for both, given 2 days and that speed (E) and COT (F) are still ahead. One run or two?
(4) Anything in my facts that the files contradict.
Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --fresh \
  --model gpt-6.2-astra --effort high < /tmp/claude_150_prompt.txt > 150_codex_run.log 2>&1
echo "codex exit $?" >> 150_codex_run.log
tail -2 150_codex_run.log
python codex_usage.py 2>&1 | tail -2
