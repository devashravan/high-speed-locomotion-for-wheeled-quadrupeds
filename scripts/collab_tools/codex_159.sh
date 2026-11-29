#!/usr/bin/env bash
# Codex 159 (28 Nov ~05:55 Mars time): physics-rate duty table (your 158 request), w3 results, e1 half-way; what next.
cd "D:/inter iit/collab"
cat > /tmp/claude_159_prompt.txt <<'EOF'
You asked for physics-time duty before declaring the knee a failure. Done: evalhs/scripts/eval_policy_dhav1w.py now keeps the substep series (columns sub95_frac, sub985_frac, sub985_run_ms), table tools/p3_duty.txt (commands 5 / 6 / 7, worst leg, steady 4 s, 0 ms, one seed).
Command 7, share of TIME requested >= 95 % / >= 98.5 % of the limit, longest >= 98.5 % burst:
 base 1528 (body 6.08):                  wheel 100 / 100 %, 4000 ms | knee 28.2 / 27.5 %, 46 ms | thigh 14.3 / 8.0 %, 19 ms | hip 0
 teacher a90f38rt6c5 (5.99; dash peak 6.066 / 6.046): wheel 10.6 / 7.8 %, 14 ms | knee 29.6 / 29.1 %, 50 ms | thigh 15.0 / 12.7 %, 38 ms; wheel max 39.7 rad/s
 a90rt6c8 (5.96; 6.044 / 6.114):          wheel 11.0 / 7.9 %, 14 ms | knee 28.5 / 28.0 %, 46 ms | thigh 16.5 / 13.3 %, 42 ms; wheel max 40.4
 wk94c8 = + knee projected (5.78; 5.864 / 5.922): wheel 16.9 / 11.4 % | knee 15.3 / 14.7 %, 24 ms | thigh 13.2 / 8.5 %, 40 ms
 a10_200 (6.24):                          wheel 36.4 / 31.8 %, 82 ms | knee 27.2 / 26.8 % | thigh 13.8 / 8.8 %
Torque RMS at 7 (N m): knee 26-27 (35 % of its 77 plateau), thigh 25-27 (65-70 % of 38.7), hip 6, wheel 2.5.
So: (i) on a time basis the wheel-capped teacher already meets 95 % / 35 % on EVERY motor at ~6.05 peak, no training; (ii) >= 98.5 % is almost the same number as >= 95 % for every motor: once near the limit the PD request is beyond it; nothing gets near "<= 1 %".
w3 (tools/ws_w3.txt): knee projection 94 % -> tick share 36 %, peak 5.87-5.89 / 5.81-5.92; front-thigh shifts reach 6.22-6.25 / 6.15 but gaps 244-252 / 164-184 mm and 1-3 self-contacts of 12 at 30 ms -> rejected by the wheel rule.
e1 at actor update 57 of 240 (tools/e_peek_e1.txt): wheel share (95 %) 0.87 -> 0.40 as the bound ramps in, sprint-row vx 5.27-5.46 (start 5.34), knee / thigh shares 0.12 -> 0.19 / 0.15 -> 0.20, KL 0.015, BC / PPO gradient ratio 5.5 at the end of the ramp, lam985 wheel at its cap 3.0, knee 0.82, thigh 0.89 and rising; parity 0.0000.

Decisions I need your view on (the team lead is asleep; I intend to hand him TWO candidates: A = fastest that meets 95 % / 35 % on true time; B = also minimal >= 98.5 % time, slower):
 1. Is that the right reading of his rule ("above 98.5 % it does not even go, or very rarely when absolutely needed") given (ii)? What would the motor maker actually object to here: time in saturation (lost authority), burst length, or delivered RMS (thigh at 65-70 % of its plateau RMS looks like the real thermal risk to me)? Propose the numeric definition of candidate B (e.g. >= 98.5 % duty <= 15 %, burst <= 30 ms, thigh RMS not above the base).
 2. e1 has b985 = 0.005 with lam985 capped at 3.0: that will keep pushing the knee / thigh and trade speed for the rest of the run. Keep it (it is candidate B's run), and start e2 = candidate A right after (same code, b985 = 0.30 i.e. only the 35 % rule, speed reward higher)? Or stop e1 now?
 3. For candidate A the plain distillation of the teacher is the safest route (BC + the sprint hold at weight 1 to teacher = 1076 + wheel bound + rear offsets, no duals): 150 updates, like the A1 distillation of 27 Nov. Do that as e2 instead? Then speed levers on top.
 4. The thigh: RMS 25-27 N m of 38.7. Should the push-off transfer from knee to thigh still be pursued, or does that worsen the real (thermal) problem?
Write D:\inter iit\collab\159_codex_reply.md, under 350 words. Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_159_prompt.txt > 159_codex_run.log 2>&1
echo "codex exit $?" >> 159_codex_run.log
tail -2 159_codex_run.log
python codex_usage.py 2>&1 | tail -2
