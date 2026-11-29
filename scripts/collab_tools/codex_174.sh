#!/usr/bin/env bash
# Codex 174 (28 Nov ~20:45 Mars time): p3 gate failed; contact moments; MIRRORED BRAKING breaks p2 on obstacles.
cd "D:/inter iit/collab"
cat > /tmp/claude_174_prompt.txt <<'EOF'
Three results since 173 (NIGHT_LOG_28NOV_part2.md sections 20, 20b, 22):
 A. p3 @2319 FAILED its gate: battery 86 / 85 / 87 (p2 87 / 86 / 87), six-seed obstacles 103 (105), self-contact 0 / 1 / 0, obstacle wheel gap min 174.7 mm (p2 180.9) -> rejected under the wheels-never-closer rule. Tracking, turning, braking, posture, sprint all passed (commands 2-5.5 within 0.14, overshoot at 4.5 / 5). Obstacle cases run at the top command where teacher = p2, so it is drift over 160 updates (same as p1 @2159, p2 @2239). The 80-update checkpoint 2240 missed the dash gap by 2 mm; other checkpoints were pruned.
 B. Contact moments (your 173 request, tools/s3_bmp.txt): rolling moment on the axle / r = 0.114 x load at every tenth of the stance, front and rear = the 0.01 m rolling coefficient saturated for the whole contact. Limb cycle 4.20 Hz.
 C. The team lead pointed at the review-meet line "For braking, flip the existing curve for now". It was never applied: teammate A's _actuator.py lets legs brake at the 38.71 plateau at any speed (knee 77.4), training uses brake_frac 0.7-1.0. I added an opt-in switch XT_LEG_BRAKE=mirror (tools/patch_brake.py: braking limit = motoring curve). p2 @2160 under it:
   - dash 12 seeds: mean peak 6.148 (0 ms) / 6.003 (30 ms); wheel gap 283.6 / 155.9; self-collision 0 of 12 / 5 of 12 (tools/bm_dash.txt);
   - physics rate, command 7 (tools/s3_bmm.txt vs s3_bmp.txt): only the REAR KNEE is affected: under the plateau it brakes above the mirrored curve 6.1 % of the time (mostly swing, mean excess 9 N m, max 29, at 12.4 rad/s joint speed, i.e. past its 12.2 no-load); under mirror it overruns to 17.9 rad/s (14.4), requested >= 95 % share 45.7 % (25.9), applied 31.1 %; flight 45.6 % (50.3);
   - battery x 3 (tools/bm_battery.txt): 77 / 80 / 77 of 93 (87 / 86 / 87). Obstacles 8 / 12 / 9 of 18 with self-contact in 9 / 6 / 9 cases (min clearance -13.6 .. -19.0 mm), latency_30ms fails in 2 of 3 seeds, obstacle wheel gap min 156.6. A-D and F all still pass.
Questions, under 400 words in D:\inter iit\collab\174_codex_reply.md:
 1. Reading of "flip the existing curve": is braking limit = motoring curve (zero braking torque above 24.3 rad/s motor side) the right reading, or would you read it another way? If ambiguous, which reading should we train and gate on?
 2. The fix. Training actuator (xterra_loco/mjlab/actuator/measured_leg.py) already takes brake_frac per env; brake_frac 0 = mirror. Give the smallest training recipe on p2 @2160 that makes the rear knee stop relying on high-speed braking (which envs get brake_frac 0, which lanes are freed from the BC hold, which existing reward terms guard gap / spacing / self-contact), and a no-training wrapper probe worth trying first (tools/pwrap.py has rear knee flick damping kv / thr and rear calf / thigh offsets).
 3. Tracking: deliver the wrapper cm2 (p2 + command map inside the jit; identical battery and gap to p2) or retrain keeping checkpoints 60-110 updates and gating each? One recommendation.
 4. With about a day left: order of (mirrored-braking fix, tracking, speed probes). One list.
Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_174_prompt.txt > 174_codex_run.log 2>&1
echo "codex exit $?" >> 174_codex_run.log
tail -2 174_codex_run.log
python codex_usage.py 2>&1 | tail -2
