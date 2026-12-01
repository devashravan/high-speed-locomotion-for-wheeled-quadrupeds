#!/usr/bin/env bash
# Codex 191 (29-30 Nov night, astra high): final design of run m2a. The team lead: flipped braking goes INTO m2a, "do it",
# "give it your everything ... a good high speed which is ultra stable".
cd "D:/inter iit/collab"
cat > /tmp/claude_191_prompt.txt <<'EOF'
The team lead's decision after your 190: flipped braking goes INTO m2a ("do it ... give it your everything ... a good high speed which is ultra stable"; a little speed below 6.5 is fine). You were right on that point and I was wrong. New measurements since 190, then the run I intend to launch within the hour. Tell me what to change. Reply in D:\inter iit\collab\191_codex_reply.md (edit nothing else), under 450 words, decisions not essays.

NEW FACTS (m1 @2460 unless stated)
 1. Push hand-back wrappers (earlier / later steering switch, trunk-shake switch): push group 19-21 of 23 on every variant, same as the reference. p2: 23 / 23 / 23.
 2. Every push failure is "push: not recovered", never a fall. The evaluator's rule: v_err = |planar velocity - command|; tolerance = max(0.2, 1.5 x mean v_err in the second before the push); recovered = v_err stays inside it for 0.5 s within 4 s. Trace of D:max_left (command 7, heading hold gain 2 / cap 1 rad/s, 250 N x 0.1 s) [tools/pushdiag.txt]:
      p2      before 5.98 m/s (tolerance 1.54): dips to 5.40 at +1.2 s, back to 5.7-5.8; yaw command -0.6 then +0.37; lateral +0.48 / -0.42 m; roll peak 7.3
      m1      before 6.26 (tolerance 1.16): falls to 4.68 at +1.8 s and is only 5.0-5.2 at +4 s; yaw command -0.79 then +0.44 (it sits in or beyond the 0.3-0.6 hand-over band nearly the whole window); lateral +0.74 / -0.41; roll 9.3
      tqwa750 alone: 6.22 -> 4.56, lateral +0.84 / -0.76, roll 12.4: the fast gait itself slows under a yaw command and steers worse than p2.
    So the faster policy gets the TIGHTER tolerance, and even an instant switch to p2 would fail it (p2 runs 5.4-5.8 while it steers back).
 3. Training config: push_force (250 N, 0.1 s, cooldown 5-10 s) has exclude_attr _xt_pure; the sprint / exam envs carry that flag, so a sprinting robot is never pushed in training. (An agent is tracing exactly which envs, and whether any row has cmd_x > 5 with a yaw command.)
 4. Flipped braking, m1 @2460: no delay 6.519 m/s, 0 contacts in 36; 30 ms: wheel contact in 34 of 36, 2 falls; obstacles 6 / 4 / 4 of 18 (p2 8 / 12 / 9). Plateau obstacles on six seeds: 99 of 108 (p2 105).
 5. Launch: front-support pitch feedback that fades out as the wheels spin up (8 -> 16 rad/s), gain 3.5: dip 4.4 -> 3.4 unloaded, 5.2 -> 4.1 with 10 kg, 9.6 -> 7.4 with 10 kg forward, dash unchanged (6.522 / 6.472), BUT with 30 ms delay the launch gets worse (4.7 -> 5.3, worst seed 8.2). Gentler variants are being tested; if none passes the delayed case the launch goes the PPO route.
 6. Training braking law: limit = max(brake_frac x plateau, motoring curve); brake_frac 0 = flipped. Today exact_frac 1.0 forces brake_frac 1 on every env; a one-line hook gives a mirrored share.

RUN m2a AS I WOULD LAUNCH IT (TrackBCPPO, start m1 @2460, lambda 1000, LR 2e-5 fixed, 300 actor updates, checkpoints every 10)
 E1 flipped braking on 75 % of envs, plateau on 25 % (the rule's reading is still ours; I want both to pass).
 E2 self-contact ends the episode on every tile (-100, was flat only).
 E3 pushes switched on for 30 % of the sprint envs (same 250 N x 0.1 s).
 E4 steering at top speed: the turn lane's forward range goes from 2.0-5.5 to 2.0-7.0 so that rows with cmd_x > 5 and a yaw command exist.
 L1 rows with cmd_x <= 5: p2 @2160 as today, ordinary rows at weight 0.2 (was 0.01), stand 1.
 L2 flat, straight, unloaded rows above 5: frozen m1 @2460 at weight 0.1 (not 1: under flipped braking with delay that sprint touches wheels, so PPO must be able to move it).
 L3 every other row above 5 (rough tile, payload, steering, hence also the seconds after a push once the heading hold steers): free.
 R1 new dense term on rows above 5: -2 clip((0.205 - d) / 0.033, 0, 1)^2 with d = smaller same-side axle distance (your 190 formula).
 R2 launch: only if no wrapper passes: -2 clip((dip_deg - 3) / 3, 0, 2)^2 in the first 0.5 s of an episode commanded above 5.
 Screens at 60 / 120 / 180 / 240 / 300 under BOTH braking laws: 36-seed dash at 0 / 30 ms, obstacle group, push group, then battery + posture on the best.

QUESTIONS
 A. E1: 75 / 25, or all flipped? L2: 0.1, or your 0.05, or split by the env's law (higher on plateau envs, lower on flipped ones; the actor cannot see the law)?
 B. Pushes: given fact 2, what should the policy be rewarded for in the seconds after a push at top command: keep the sprint speed and accept a slower return to the line, or follow the yaw command and shed speed? Our battery wants the first; a real robot wants not to fall. Which reward change, if any, in terms of "suppress / keep forward tracking, yaw tracking, lane term" for those rows?
 C. Is R1 enough for the flipped-braking contacts, or do you also want the knee over-speed term of the 28 Nov plan (sum over knees of ((extension speed - 11) / 2)^2 above 11 rad/s)? One answer.
 D. 300 updates at 2e-5 with this many changes: too few, enough, or split into two runs? If split, which changes go first.
 E. The single most likely way this run makes the policy WORSE, and the log quantity that shows it by update 60.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_191_prompt.txt > 191_codex_run.log 2>&1
echo "codex exit $?" >> 191_codex_run.log
tail -2 191_codex_run.log | cut -c1-220
python codex_usage.py 2>&1 | tail -2
