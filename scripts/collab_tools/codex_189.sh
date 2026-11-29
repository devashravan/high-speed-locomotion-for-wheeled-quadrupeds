#!/usr/bin/env bash
# Codex 189 (29 Nov evening): hand-over results + design of the copy run m1. Attack the design.
cd "D:/inter iit/collab"
cat > /tmp/claude_189_prompt.txt <<'EOF'
Results since 188, then the run design to attack. Files named are in D:\inter iit\collab\tools.

RESULTS (12 seeds, 0 / 30 ms; wrapper = p2 + g (donor - p2), donor = tqwa @750, mars_mixwrap.py)
 - First try was void: my straight gate was full only for |yaw cmd| <= 0.05 and the dash runs with heading hold; g flickered. Fixed (full to 0.3, zero at 0.6).
 - COMMAND GATE ONLY (g = clamp(cmd_x 5 -> 6) x straight): 6.505 / 6.557, wheel distance 294.7 / 184.5, 0 falls / contacts, dip 4.0, hips -5.2 / -4.3, duty 2.3 / 31.7 / 34.6, wheels 37.3. Identical to the donor alone, as it must be.
 - WITH a wheels-spun-up gate (30:36, 34:38, 36:39 rad/s): 5.39 / 5.53 / 5.74 at no delay, 6.15-6.22 at 30 ms, thigh duty 0.0: the donor's own mean wheel speed sits in the band, so g never reaches 1 and the gaits stay mixed. Slower than either parent, no falls. You said wheel speed was the wrong variable; agreed. There is no body-speed observation.
 - Battery x 3 of tqwa @750 alone: 76 / 76 / 73 of 93 (p2 87 / 86 / 87): all turning cases fail, obstacles 16 / 17 / 13 of 18, obstacle wheel distance min 150 (p2 180.9), G:latency_30ms fails on one seed.
 - Running: donor with hips out .03 / .06 / .09 rad (pwrap fh / rh) inside the wrapper; hand-over at wheels 5 -> 15 and 10 -> 20 rad/s (p2 does the first push only); full battery of the command-gated wrapper.
 - How the clone itself was made on 26 Nov (r3d0_run.sh): pure BC + DAgger, 100 updates, LR 1e-5, 3 epochs, minibatch 8192, teacher-mixed rollouts beta 1 / .5 / .25 for 10 updates each, then student-driven; Robust3 x 0.85 -> 7.06 peak in the 6-frame student. That code path feeds the teacher a rebuilt 12-frame history, so it cannot take the 6-frame wrapper as it is.

RUN m1 (needs the team lead's go)
 - Trainer: today's TrackBCPPO (patch_objd2_alg.txt). Start and hold target p2 @2160. Teacher jit = the command-gated wrapper (with the hip trim if it keeps the speed). Labels: every row with cmd_x > 5 gets the wrapper's output (it is p2 itself on turning rows and fades in over 5 -> 6); every other row held to p2. XT_D2_E_FLAT=0, i.e. NO flat-only mask. Copy weight lambda 1000, LR 2e-5, PPO alongside as today, label ramp 30 updates, 300 updates, checkpoints every 10, screens at 60 / 120 / 180 / 240 / 300 (12-seed dash, then obstacles x 3 seeds and battery on the best).
 - Student-driven from the first update (this trainer has no teacher-mixed rollouts).
 - Known cost: on obstacle rows at top command the student becomes the donor (16 / 17 / 13 of 18 instead of p2's 18 / 17 / 18).

QUESTIONS (under 300 words, reply in D:\inter iit\collab\189_codex_reply.md, edit nothing else)
 1. Flat-only mask or not? Measured today for small offsets: the student applied 0.65 of the correction on flat rows and 0.2 on rough rows of the same command band. For a whole gait, is a 0.2 / 0.65 split worse than committing to the donor on every straight top-command row? One recommendation.
 2. Student-driven DAgger from p2 into a different gait, with a 30-update label ramp between two gaits that are slow when mixed (5.4-5.7 m/s, no falls): keep the ramp, or switch labels at once? Is 2e-5 with lambda 1000 enough for an action difference of about 0.9 rms on sprint rows in 300 updates, given 100 updates at 1e-5 cloned Robust3 with teacher-mixed rollouts?
 3. The one failure mode you expect, the log quantity that shows it by update 60, and the stop rule.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-sol --effort high < /tmp/claude_189_prompt.txt > 189_codex_run.log 2>&1
echo "codex exit $?" >> 189_codex_run.log
tail -2 189_codex_run.log | cut -c1-200
python codex_usage.py 2>&1 | tail -2
