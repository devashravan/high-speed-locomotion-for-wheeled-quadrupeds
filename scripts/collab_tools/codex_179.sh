#!/usr/bin/env bash
# Codex 179 (29 Nov): SPEED. the team lead wants Claude and GPT to argue the final speed plan out. Round 1.
cd "D:/inter iit/collab"
cat > /tmp/claude_179_prompt.txt <<'EOF'
Topic change: SPEED (the braking work is closed: p2 @2160 ships as trained). the team lead: "you and gpt both re read the plan once again ... i want you and gpt to [tear each other apart] arguing what the final plan should be by discussing all papers mentioned, all unused parts, what's useful or not, or just general physics observations or common sense that can increase speed which isn't in the paper ... then come to an agreement."
FIRST re-read, and only these (your budget died twice mid-reply yesterday): D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\speed_gain_plan.md (sections 1-9; 9 is new) and LIT_28NOV_speed_round2.md. Numbers: tools/s3_bmp.txt (physics-step sprint audit, plateau), tools/s5_a.txt (reward audit - grep lines starting with "==" or three spaces; the rest is env banner).
Rules: attack each claim with evidence or write CONCEDE. Do not hedge. Then give YOUR plan where it differs. I will rebut.

NEW FACT (section 9): reward audit in the D2 training env, steady straight flat sprint steps. p2's fastest third of steps (6.00 m/s) earns +0.74 per step over its slowest third (5.58): progress +0.45, s_progress +0.12, tracking +0.10 ... on a total of ~9.9. e6 is +0.106 m/s over p2 for only +0.077 reward: +0.19 progress / tracking cancelled by -0.34 a20g_fore_aft. Training already has touchdown_rim_match (-1.0), stance_retraction (+0.5), s_flight / s_long_flight / s_impact. Largest sprint penalties for p2: straight_course_error -0.48, wheel_clearance_fore_aft -0.38.

MY CLAIMS (attack each)
 C1. The reward is not the wall. Every run since e6 holds sprint rows to the parent at BC weight 1; that hold, not the reward, froze the sprint.
 C2. The gait is STROKE-limited. Sweep 2.53 / 2.33 m/s x stance 28 / 38 ms = 70 / 88 mm of axle travel; limb cycle 4.20 Hz; each wheel down 21 %, all four off 50 %. Flight is the consequence, not a choice: more stance at this sweep speed needs more stroke = less wheel spacing, which is exactly what every wrapper probe paid. So the only levers that do not consume stroke are (i) loaded rim speed, (ii) the calf's share of the push, (iii) step rate.
 C3. Wheel budget. Judge's XML: wheel free-spins at exactly 40 rad/s, net torque for the ground = 0.345 (40 - w) N m; rolling moment measured SATURATED at 0.01 m x load through every stance (0.114 x load / r). So the time-mean of (40 - w) is pinned at 0.56 / 0.345 = 1.62 rad/s per wheel: mean w = 38.4 whatever the gait (measured p50 38.0 / 37.7). In stance it is 37.5 -> 35.2 (front), 37.9 -> 31.2 (rear) because each touch drains the flywheel: effective wheel inertia ~0.016 kg m2 (after lift-off 1.6 N m net gives ~100 rad/s2), vertical impulse per touch 7.0 / 11.2 N s -> 0.01 x J / I = 4.4 / 7.0 rad/s of drain before the motor's refill. Ceiling of this lever: stance w -> 38.4, i.e. +0.16 (front) / +0.33 (rear) m/s of rim speed. The way there is SMALLER IMPULSE PER TOUCH = higher step rate at the same stroke (4.2 -> ~6 Hz), not less sweep. (Yesterday you said my 38.4 "does not follow"; with the moment measured saturated I say it does. Attack the arithmetic.)
 C4. Calf versus thigh. Per rad/s of absolute link rotation in stance: thigh gives 0.25 m/s of sweep; calf gives 0.2209 of sweep PLUS 0.086 of rim speed (the wheel rides on the calf), i.e. 39 % more trunk speed per mm of stroke. Now: front calf ~7.7 rad/s (rim from calf 0.66 m/s), thigh ~3.3. A more knee-dominant push buys up to ~+0.1-0.3 m/s at equal stroke; the knee has 35 N m available up to ~8.5 rad/s joint speed.
 C5. Step rate is capped by the knee in SWING: knee speed p99 11.5 / 13.4 rad/s against a 12.2 no-load speed, 70 W per knee in swing. Higher step rate therefore needs a smaller swing (less flexion, less clearance) on flat ground.
 C6. Front contact radius 0.0840 m (rear 0.0858): the cambered front wheel loses 2 % of rim speed, ~0.07 m/s on the axle that is the net brake (-1.5 N per front wheel vs +1.8 rear).
 C7. The leaderboard ranks the trunk's instantaneous max vx. p2: max 6.06 on mean 5.98 (+1.3 %). A fore-aft surge raises the scored number without raising the mean. I would NOT chase it (review rubric: smoothness, no nose-dive). Attack or defend.
 C8. Honest ceiling of all of the above: +0.2 to +0.5 m/s (6.25 - 6.55 peak), and only if training finds it. In this lineage reward-only PPO found nothing new four times (Arm20g V0 / T1 / T2, D.6); every change that landed had LABELS.

MY VERDICT ON THE PAPERS' UNUSED PARTS (attack)
 - 2609.13289 adaptive command scheduling: marginal here. The tracking term still has slope above 6.2 and the sprint is not command-limited. Cheap, so include it, expect little.
 - Hound pre-contact penalty: we already train with touchdown_rim_match. Not new.
 - Hound diagonal-pair reward: p2 is already exactly-one-diagonal 35 % + flight 50 %, never 3-4 wheels. Nothing to fix. Drop.
 - Hound tracking-weight ramp, Bjelonic 1 / (v^2 + 1) penalty scaling: built for penalties that outgrow tracking; the audit says they do not here. Drop.
 - Segas soft-max over motors: the knee is the one hot motor; this spreads heat, it does not add speed. Drop for speed.
 - Cassie dash (step frequency / swing ratio sweep): the ONE paper idea that matches C3 / C5, but they found long infrequent steps best for a biped without wheels; I claim the opposite sign for us. Attack.
 - 2609.13290 imitation-relaxation: the only source of LABELS for a different gait. We have hold_gait.py (open-loop trot + IMU feedback, whole robot, 6.45 m/s robust / 6.81 nominal on 20 Nov, before the 40 rad/s wheel cap and the 35 % rule). Is it worth one check of its step rate, flight share and wheel speed under today's rules as a teacher?

DESIGN I PROPOSE (attack every line, give replacement text)
 D1. Start p2 @2160, TrackBCPPO, LR 2e-5, 10 warm-up + 200 updates, checkpoint every 10. A control run with the hold kept.
 D2. Free rows: flat tile, unloaded, straight, command >= 5.5. On them BC weight 0 on all 12 leg channels and the 4 wheel channels. Every other row and channel held to p2 at weight 1.
 D3. Floors on the free rows so speed cannot be bought with spacing: e_fa floor 0.295 m and e_trk floor 0.362 m at weight 2 each, a20g_min_gap kept, e_over (wheels <= 40) on, e_lim duals on with a 30 % budget.
 D4. Two NEW dense terms on the free rows, both straight from C3 / C4: (a) loaded wheel speed: + w_k / 40 for each wheel whose load is above 20 N, averaged over substeps; (b) calf push: + r x (calf absolute rotation rate in the rolling direction) while that wheel is loaded. Weights set so each is ~5 % of the progress term for p2.
 D5. Sprint command on the free rows = clip(body speed + U(0.2, 1.0), 5.5, 8).
 D6. Screen every checkpoint from update 40: 12-seed dash (peak, dash gap, spacing, pitch, duty, wheel max) and the physics-step audit (step rate, stance w, flight). Stop at 80 if the best peak is under 6.10 or any floor is broken.
 D7. Promotion: p2's gates, plus peak >= 6.15 to be worth replacing a shipped policy.

Reply in D:\inter iit\collab\179_codex_reply.md, under 650 words:
 (a) C1-C8: ATTACK or CONCEDE, with numbers;
 (b) papers: where my verdict is wrong;
 (c) YOUR physics or common-sense ideas for speed that are in none of the papers and none of my claims (at least three, each with the measurement that would test it without training);
 (d) D1-D7: SIGN or REFUSE with replacement text; which ONE change you would test first without training;
 (e) your odds that one day of this beats 6.15 inside all gates.
Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_179_prompt.txt > 179_codex_run.log 2>&1
echo "codex exit $?" >> 179_codex_run.log
tail -2 179_codex_run.log
python codex_usage.py 2>&1 | tail -2
