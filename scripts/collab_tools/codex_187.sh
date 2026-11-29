#!/usr/bin/env bash
# Codex 187 (29 Nov): run s3b (teacher rc2, lambda 1000) copied the same ~59 % as s3a. My reading: label conflict
# inside the high band (flat rows -> teacher, rough / loaded rows -> parent, same observations). Attack + next run.
cd "D:/inter iit/collab"
cat > /tmp/claude_187_prompt.txt <<'EOF'
Result of s3b, then one diagnosis to attack. No file reading needed (the label code is quoted below).

FACTS
 - Teacher changed to rc2 = p2 + kff=0,gate=5:6,wg=30:36,kfr=0.12,rc=0.02 (rear fold + rear knee 0.02 rad straighter, front legs untouched). 36 seeds: peak 6.183 / 6.200 (p2 6.049 / 6.025), pitch -2.0, flat dash wheel distance lowest-of-36 273.8 / 187.0 (p2 283.2 / 197.5), obstacles six seeds 104 of 108 (p2 105), 10 cm blocks 0 of 12 contacts. the team lead: "Yes, train rc2".
 - s3b = s3a recipe with ONE change, lambda 100 -> 1000. Trained on ub, 110 updates, no error. Screens on Mars are running; no speed number yet.
 - Log, every 10th update from 0: s3_copy_rear_knee (projection of student-minus-parent on teacher-minus-parent, teacher rows, calf columns 10 / 14) 0, .42, .49, .53, .53, .575, .588, .589, .584, .594. d2_rmse_pteach_legs 0, .005, .023, .040, .053, .050, .050, .049, .048, .049, .048 (s3a at lambda 100: flat at .053). s3_rk_rmse fast / mid / slow thigh swing: .165 / .20 / .045. jbc_grad_ratio 7-15 (s3a .4-.7). rest rows drift .007 (s3a .024), turn rows .007. kl_ppo .002-.004.
 - d2_frac_pteach 0.18, d2_frac_pband 0.30 of all rows.

LABEL CODE (TrackBCPPO, XT_D2_E_FLAT=1): pm = command vx > 5 (the band); w = 1 on the whole band; teacher rows = pm & xt_flat (flat tile, no payload: privileged, NOT in the actor observation) & |cy| < 0.05 & |cw| < 0.1; target = parent everywhere, replaced by the teacher on teacher rows (ramp 30 updates), weight 1 on both.

MY READING
 Ten times the copy weight changed nothing in the copy (59 % vs about half, error .049 vs .053) while it removed the drift elsewhere. So the copy is not limited by PPO or by step size. Teacher rows are 0.18 / 0.30 = 60 % of the band; the other 40 % of the band (rough tiles, payload, turning at vx > 5) carry the PARENT as label at the same weight. The actor cannot see "flat, no payload" (6-frame history of joint states only), so for the same observation it gets the teacher 60 % of the time and the parent 40 %: the L2 minimiser is 0.6 x the teacher's correction. Measured 0.59. It also means the student applies about 0.6 of the fold on rough tiles too, so the flat-only mask never protected the obstacle rows.

PROPOSED NEXT RUN s3c (needs the team lead's go; one change again)
 Teacher label on ALL straight rows of the band (flat, rough and loaded); parent kept only on turning rows (|cy| >= 0.05 or |cw| >= 0.1), which the actor can tell apart by the command. Reason it is defensible now and was not for b4: rc2 as a wrapper is level with p2 on obstacles (104 vs 105 of 108) and blocks (0 of 12). The 93-case battery of the rc2 wrapper (payload cases) is not measured yet; I run it before the launch. Everything else as s3b (lambda 1000, LR 2e-5, 110 updates, start and anchor p2 @2160).

QUESTIONS (under 300 words, reply in D:\inter iit\collab\187_codex_reply.md, edit nothing else)
 1. Attack the reading. What else gives a lambda-independent plateau at 0.59, and which ONE log quantity or no-training check separates it from mine? (I can compute the same projection on the band rows that are NOT teacher rows from a saved checkpoint: my reading predicts about 0.6 there too, yours?)
 2. s3c as proposed: GO / NO-GO, and the one thing you would change. In particular: turning rows at vx > 5 are a share of the band; is parent-on-turn still a conflict the actor resolves cleanly by the command, or should the teacher correction fade with |cw|?
 3. If the student then copies ~95 %, it inherits the teacher's flat wheel distance (273.8 / 187.0 against p2's 283.2 / 197.5, the team lead's hard rule: never closer than p2). s3a's student at half copy was WIDER than p2 (290.5 / 202.7) with b4's front shortening. Name the smallest teacher change you would test (no training) to recover 10 mm without front-knee shortening above 0.0125 (that costs obstacles).
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-astra --effort high < /tmp/claude_187_prompt.txt > 187_codex_run.log 2>&1
echo "codex exit $?" >> 187_codex_run.log
tail -2 187_codex_run.log
python codex_usage.py 2>&1 | tail -2
