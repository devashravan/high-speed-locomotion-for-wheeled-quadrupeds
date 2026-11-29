#!/usr/bin/env bash
# Codex 156 (28 Nov ~05:00): first audit table + literature file -> Codex's analysis and the concrete first steps.
cd "D:/inter iit/collab"
cat > /tmp/claude_156_prompt.txt <<'EOF'
Two new files for you to analyse (the team lead asked that both of us study them in depth):
 - tools/p0_over95.txt : first audit, his eval via evalhs/run_hs.sh, legs on the Discord dyno law, wheels on the deploy line, 10 s flat runs, last 4 s, worst leg per joint type, one seed, 0 ms. Columns: applied >= 95 %, on-limit, REQUESTED >= 95 % (tick max of the substep ratio - your objection in 155 stands, substep shares are not exported yet), p99 of requested / limit, longest >= 98 % run, |dq| max. Plots: C:\Users\acer\Desktop\torque_study\<model>\ (joint_stats/<leg>/vx_*_{transient,steady}.png, wheel_stats/...). You may open the PNGs.
 - LIT_28NOV_speed_under_limits.md : literature search (CaT, N-P3O, Kim et al. indicator budgets, Hound's voltage envelope + diagonal-pair reward, BP2's body-speed-neighbourhood command sampling, p = 20 power-mean load penalty).
My reading of the audit:
 base 1528: wheels requested >= 95 % for 100 % of the time from command 4 up (89 % at 3), p99 1.61 x the limit (target near 45, wheel at ~41, kd 0.5), wheel |w| max 40.8-42.0 (> 40); calf 29 % at command 6 and 50 % at 7 with p99 32-91 (requests into ~zero capacity: |dq| max 13.9-14.6 rad/s is past the measured knee no-load 12.15, in swing); thigh 5.5 / 17 %; hip 0.
 a10_200 at 5.8 (body 6.20): wheel 45.5 %, longest >= 98 % run 120 ms, wheel |w| max 39.2; calf 46.5 %; thigh 15 %. So the teammate's "no limits" claim fails the rule, but its WHEEL channel is the pattern we need (6.20 m/s with wheels under 40 rad/s and on the line less than half the time).
 a1e_919 = same picture as 1528.
Questions, under 450 words in D:\inter iit\collab\156_codex_reply.md:
 1. Do you read the table and plots the same way? What do the wheel_stats / joint_stats plots show that the table hides (stance vs air on the wheel line, where in the stride the knee saturates, braking-side requests)?
 2. Wheels: the base asks 1.6x all the time, even in the air. What is the cheapest fix to test FIRST, with no training: a wheel-target projection (target <= w + 2 * 0.98 * tau_lim(w) / ... given kd 0.5) plus a 40 rad/s target cap, as a wrapper on 1528, at 0 / 30 ms? Predict the cost in peak. Is copying a10's wheel channel (its wheel actions as BC labels for our sprint rows) a better teacher than a projection?
 3. Knee: is the 29-50 % share real load or mostly the swing whip past no-load (a request the motor cannot serve, but harmless)? How should the criterion treat requests beyond no-load speed in swing, and what is the fix (earlier brake / smaller swing extension, as in our 27 Nov knee guard)?
 4. From the literature file: which ONE constraint formulation do we implement tonight (CaT soft termination vs dual multipliers on indicator budgets vs N-P3O), and which ONE speed idea (body-speed-neighbourhood commands, diagonal-pair reward, power-mean load) goes first after compliance? Give the exact reward / cost expression for our stack.
 5. The order of the first three runs after the team lead approves, each with its pass rule.
Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_156_prompt.txt > 156_codex_run.log 2>&1
echo "codex exit $?" >> 156_codex_run.log
tail -2 156_codex_run.log
python codex_usage.py 2>&1 | tail -2
