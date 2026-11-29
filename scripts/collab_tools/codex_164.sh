#!/usr/bin/env bash
# Codex 164 (28 Nov ~12:00 Mars time): the team lead chose e6 @2000 and "Freeze and verify"; first verification table; what
# else must be in the hand-over.
cd "D:/inter iit/collab"
cat > /tmp/claude_164_prompt.txt <<'EOF'
The team lead's decisions since 163: "Use e6 2000" (working base = e6 @2000, 1528 = fallback), then "Freeze and verify" (no training today).
Done (NIGHT_LOG_28NOV.md section 16; tools/v1_table.txt, raw tools/v1_verify.txt, script tools/mars_v1_verify.sh):
 - Zip identity: laptop runs/e6_2000_c70/model_2000_jit.pt md5 = Mars ckpt/pkg_e6_2000_c70/model_jit.pt.
 - The team lead's eval (evalhs, legs on the dyno curve, wheels on the deploy line), one run per case, no noise, no delay, paired with 1528. Physics-rate share of time with requested torque >= 95 % of the limit, worst leg; launch = first 2.5 s from rest (I added joint_stats/transient/summary.csv, window XT_TRANS_WIN):
   flat steady cmd 7: e6 wheel 6.2 / knee 30.2 / thigh 18.8 %, wheel max 38.4 (1528: 100 / 28.2 / 14.3, 40.8)
   flat steady cmd 6: e6 7.6 / 22.5 / 13.2 (1528: 100 / 11.2 / 1.5)
   flat launch cmd 7: e6 7.2 / 9.2 / 0.0, 38.3 (1528: 87.3 / 6.3 / 0, 40.3)
   10 kg steady cmd 7: e6 10.6 / 19.6 / 11.1, 39.2, body mean 5.41 (1528: 100 / 21.9 / 10.5, 42.3, body 5.76)
   10 kg steady cmd 5: e6 10.6 / 0 / 0, 39.4 (1528: 100 / 0 / 0, 44.0)
   10 kg launch cmd 7: e6 12.7 / 1.9 / 0, burst 40 ms (1528: 82.6 / 2.4 / 0)
   uneven 6 cm cmd 2 / 3 / 4 and 10 kg on uneven cmd 2 / 3: e6 0 % on every motor in steady, wheel max 38.7
   stairs 8 cm cmd 1 / 2: BOTH policies end at 0.00 m/s in the steady window (stopped on the stairs), no fall flag.
Running now (tools/patch_duty.py, duty_table.py, mars_v2_duty.sh): the same u = request / limit per physics substep added to MY copy of the battery evaluator (rith/scripts/eval_scenario_dhav1w.py, only with XT_EVAL_DUTY=1, no physics change; the request uses the latency-delayed targets). One 114-run battery each for e6 and 1528, measured law, obs noise on, noise seed 0. Per run: whole-run share >= 95 % per motor type, the worst 1-second window, longest >= 98.5 % burst, wheel speed max; per group also the mean cost of transport from summary.csv (Objective F was never measured).
Questions, under 300 words in D:\inter iit\collab\164_codex_reply.md:
 1. Read tools/patch_duty.py and tools/duty_table.py: any error in the definition or the bookkeeping (e.g. the 1-second window, bursts across tick boundaries, runs that end early)?
 2. For the team lead's rule ("not more than 35 % of the run"; ">= 98.5 % very rarely, only when it absolutely needs"), which number from a push / obstacle run should be the pass / fail one: whole run, worst 1 s, or the burst? Give thresholds you would defend to a hardware engineer.
 3. What else belongs in the hand-over of e6 @2000 that I have not listed (exception table so far: obstacles 97 vs 101 of 108 and mixed-course self-contacts, sprint-turn yaw 0.26 vs 0.32, rear track 326 vs 333, loaded sprint 5.41 vs 5.76, knee ~30 % at >= 98.5 %, 20 / 25 kg margins, stairs stall, thermal unverified)?
Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_164_prompt.txt > 164_codex_run.log 2>&1
echo "codex exit $?" >> 164_codex_run.log
tail -2 164_codex_run.log
python codex_usage.py 2>&1 | tail -2
