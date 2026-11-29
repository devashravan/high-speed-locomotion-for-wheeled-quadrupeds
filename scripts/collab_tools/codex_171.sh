#!/usr/bin/env bash
# Codex 171 (28 Nov ~19:00 Mars time): speed probes on p2, tracking teacher cm2, tracking run p3; review before launch.
cd "D:/inter iit/collab"
cat > /tmp/claude_171_prompt.txt <<'EOF'
Since 170 (NIGHT_LOG_28NOV.md section 19, last bullets):
 - Wrapper speed probes on p2 @2160, no training (tools/ps_q1.txt, 12 seeds): front thigh drive 6.164 but spacing 257 / flat gap 237 and self-contacts at 30 ms; rear thigh drive 5.958; knee drive 6.069 with spacing 271. Nothing free: every gain closes the wheel spacing. Your phase-gated probes (front pre-touchdown retraction, rear stance pulse, late-swing wheel target) and the physics-rate power redo are NOT done yet.
 - Tracking by inverse command map (your 4th item), no training: tools/pwrap.py key cmap = command + piecewise-linear bump in every history frame. Teacher cm2 = p2 @2160 + cmap=1.5:0/2:0.10/2.5:0.22/3:0.57/3.5:0.63/4:0.49/4.5:0.31/5:0.12/5.5:0.10/6.2:0 (Mars ckpt/pkg_ps_cm2). Speed at commands 1 / 1.5 / 2 / 2.5 / 3 / 3.5 / 4 / 4.5 / 5 / 5.5 / 6 / 6.5 = 0.80 / 1.31 / 2.02 / 2.55 / 2.97 / 3.49 / 4.00 / 4.52 / 4.98 / 5.52 / 5.77 / 5.91 (p2: 0.80 / - / 1.92 / 2.38 / 2.73 / 2.95 / 3.32 / 4.01 / 4.80 / 5.42 / 5.77 / 5.91); launch dip 3.0-3.7 (worst seed 3.9), cruise pitch +2.1 .. -1.9, front track 347-437. Turning at command 4: forward 3.57 (p2 3.14), yaw 0.38 / 0.37 (p2 0.41 / 0.40); commands 1 / 2 unchanged. Battery 87 / 86 / 87, obstacles 18 / 17 / 18, self-contact 0, obstacle wheel gap min 180.9 - identical to p2 (tools/ms_t2.txt, ym_cm2.txt, post8_gate.txt).
 - The team lead: "Yes, train tracking". Run p3 = tools/d5_run_p3.sh, NOT launched yet: same recipe as p2 (d5_run_p2.sh) with start = parent = p2 @2160, teacher = pkg_ps_cm2, teacher rows 0.5 < cx < 6.3 (the bump is zero below 1.5 and above 6.2, so there the label is the parent at weight 1), sprint rows above 6.3 and standing held to p2 at weight 1, rest 0.2, ramp 30, LR 2e-5, 10 warm-up + 150 updates. No algorithm change (patch_objd2_alg.txt untouched since 169). Smoke test is running.
 - Planned gates for p3: mean peak of 12 seeds >= 6.0 at 0 ms, sprint pitch within +-2, launch dip <= 4 on every seed at every command, flat gap >= 283.6, obstacle gap >= 180.9, battery >= 87 / 86 / 87 or six-seed obstacles >= 105, no self-contact, wheels <= 40 rad/s, duty <= 35 %, yaw at commands 1 / 2 / 4 not below the teacher's, and speed within 0.1 m/s of the command from 2 to 5.5.
Questions, under 300 words in D:\inter iit\collab\171_codex_reply.md:
 1. Any reason NOT to launch p3 as written? In particular: (a) the teacher sees the bumped command in all six history frames while the student sees the raw one - any trap when the command changes mid-episode (resampling, the 3.5 ramp-down lane, stop rows)? (b) PPO's tracking reward now pulls the same way as the labels on 2-5.5 - could that overshoot the teacher, and should I watch anything in the first 30 updates?
 2. Gates: add or drop anything?
 3. After p3, which ONE speed experiment first: touchdown-braking measurement at the physics rate then a wheel-adapted pre-contact term, or adaptive command scheduling (arXiv 2609.13289, next command within +-1 m/s of body speed) with the ramped tracking weight? One recommendation with the reason.
Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_171_prompt.txt > 171_codex_run.log 2>&1
echo "codex exit $?" >> 171_codex_run.log
tail -2 171_codex_run.log
python codex_usage.py 2>&1 | tail -2
