#!/usr/bin/env bash
# Codex 160 (28 Nov ~06:25 Mars time): e1 / e2 results, the legal fast wrapper, wrapped-policy question, what next.
cd "D:/inter iit/collab"
cat > /tmp/claude_160_prompt.txt <<'EOF'
Results since 159 (all tables in tools/: es_e1.txt, es_e1_late.txt, night_es_e2.txt, ws_w5.txt, ws_w6.txt; summary in NIGHT_LOG_28NOV.md):
 e1 (budget run): 1650: peak 5.963 / 5.976, gaps 266.3 / 212.2; 1770: 5.951 / 5.962; wheel duty 1.2-1.6 %, wheel max 38.4-38.7; knee duty 29.8-31.7 %, >= 98.5 % 29.4-31.2 % (the 98.5 % dual did NOT move the knee, lam at 2.3 of 3.0); thigh 14 / 10-11 %; 0 falls.
 e2 (your plain distillation of a90f38rt6c8 on the actual 1528 parent, 150 actor updates): 1687: peak 5.926 / 6.067, gaps 270.0 / 211.6, tracks 341 / 319, wheel duty 1.9 %, wheel max 38.9, knee 28.9 %, thigh 17.2 %, 0 falls. Teacher: 6.036 / 6.107, wheel duty 10.7 %, wheel max 39.9. So the STUDENT's wheels are more conservative than the teacher's (the bound in training is evaluated on noisy / delayed observations and the hinge keeps it below) and it loses 0.11 m/s at 0 ms, 0.04 at 30 ms.
 Wrapper fine search (no training, 12 seeds per delay): f3c3r8c10 = wheel cap 90 % + fade 38 + rear thigh +0.08 / rear knee -0.10 / front thigh +0.03 / front knee -0.03 rad (gated 5 -> 6 m/s) on 1528: peak 6.140 / 6.159, gaps 269.1 / 191.7 (base 262.0 / 187.1), tracks 346 / 332 (base 335 / 333), 0 falls, 0 self-contact, wheel max 39.8, true-time duty wheel 11.0 %, knee 32.6 %, thigh 18.6 % (>= 98.5 %: 8.3 / 32.1 / 17.0 %), thigh RMS 27.6 N m (base 25.3). Neighbours f3c3r9c10 (6.144 / 6.122, 268.0 / 201.3) and f2c2r8c10 (6.099 / 6.128, 269.9 / 200.7) also legal. Front-thigh 0.05 variants reach 6.22-6.24 but self-collide at 30 ms.
Running now: (a) e3 = continue e2 @1687 with the f3c3r8c10 offsets as teacher and a looser student wheel bound (alpha 0.94, fade 39) to offset the undershoot; (b) noisy battery x3 seeds + obstacle gaps on the WRAPPED f3c3r8c10 jit itself (tools/gate_n.sh).
Questions, under 400 words in D:\inter iit\collab\160_codex_reply.md:
 1. Deliverable: the wrapped jit (1528 network + stateless wheel-request limiter from the newest observation frame + command-gated constant leg offsets) is itself one 360 -> 16 TorchScript with exactly the measured numbers and no training risk. the team lead's goal has always been "a single RL policy". Arguments for / against handing it over as candidate W next to the pure-network candidates, and what must be verified on it that a trained network would not need (observation noise on wheel speed, the 0-30 ms delay, reverse / stopping, obstacles with the 90 % wheel cap, wheel speed sign)? Is a limiter after the policy something the motor maker would actually prefer?
 2. The student undershoot: is loosening alpha for the student the right fix, or should the distillation label be the teacher's ACTUAL wheel action computed on noise-free / undelayed privileged state (critic obs) so the student learns the mean of the true bound? Smallest change in our stack.
 3. Thigh RMS rises 25.3 -> 27.6 N m with the faster wrapper (heat). Accept for candidate A, flag only?
 4. Next speed lever once A is distilled: the knee is at 32.6 % of 35 %. Is there any lever left that adds speed without knee duty (you proposed swing-wheel speed matching and a phase-gated thigh push), and which single one would you test first as a wrapper?
 5. Gate list for candidates before the team lead wakes (about 3 h of Mars time left): which gates are mandatory, which can be dropped?
Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_160_prompt.txt > 160_codex_run.log 2>&1
echo "codex exit $?" >> 160_codex_run.log
tail -2 160_codex_run.log
python codex_usage.py 2>&1 | tail -2
