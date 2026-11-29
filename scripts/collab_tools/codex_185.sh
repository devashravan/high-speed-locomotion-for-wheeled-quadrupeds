#!/usr/bin/env bash
# Codex 185 (29 Nov): the team lead wants speed ("look to solve the failures"). s3a undercopied; run s3b (lambda 1000) design.
cd "D:/inter iit/collab"
cat > /tmp/claude_185_prompt.txt <<'EOF'
the team lead overruled "keep p2 and stop": "i definitely want speed else im losing the competition ... even if there are some failures look to solve them". So we solve. New facts from s3a's own log (ub, every 10th update, action units, legs):
 d2_rmse_pteach_legs  0 .007 .025 .042 .056 .054 .054 .053 .051 .052 .053   (teacher rows; ramp complete at update 40)
 d2_rmse_pband_legs   0 .006 .021 .035 .047 .045 .046 .044 .043 .043 .044
 d2_rmse_rest_legs    0 .004 .015 .017 .018 .019 .021 .021 .022 .022 .024   (rows held to p2 at weight 0.01)
 d2_rmse_turn_legs    0 .004 .017 .017 .020 .021 .021 .022 .021 .022 .023
 kl_ppo .004-.006;  jbc_grad_ratio (BC gradient / PPO gradient) 0.12 0.46 0.39 0.57 0.65 0.46 0.70 0.44 0.60 0.64
My estimate of the teacher-minus-parent label on teacher rows: about 0.12 rms (0.12 rad rear-knee fold = 0.48 action units on 2 joints ~35 % of the time, plus 0.1 on the two front knees). So the student stopped at roughly half the correction, and it got half the speed gain (6.10 of 6.154 at 0 ms).
Delayed wheel distance per seed (12 seeds): p2 mean 217.8 min 212; s3a 2210 mean 220.9 min 208; 2269 mean 222.3 min 204; teacher b4 mean 223.3 min 214. The student's MEAN is wider than p2's; one seed's tail is closer.

MY READING: BC at lambda 100 is in equilibrium with a PPO gradient about twice its size; the D2 reward still carries the anti-tuck knee terms (W_CALF 4, CALF_M 0.15, CALF_ALL 1, W_TUCKX 3), which oppose a deeper knee fold; rows off the band drift at weight 0.01. p1 / p2 copied their teachers fine because those teachers moved WITH these terms.

RUN s3b, submitted to ub now (12 min; say STOP if it is wrong and I kill it): identical to s3a except (1) lambda 100 -> 1000 (BC gradient ~5x PPO; Adam, LR 2e-5 unchanged, so the step size is the same and only its direction changes; every hold weight scales with it: rest 0.01 -> effective 0.1, turn 0.2 -> 2), (2) teacher = b4 + shake gate L = 3 (6.161 / 6.239, distance 287.8 / 216.0). Screens as before: all checkpoints dash 12 seeds, obstacles x 3 seeds, blocks 12 seeds.

QUESTIONS (under 300 words, reply in D:\inter iit\collab\185_codex_reply.md, edit nothing else)
 1. Is "equilibrium against the anti-tuck reward" the right reading of a flat 0.053, or is it the hard switch in the label (rear thigh speed < -2 rad/s) that a 2e-5 MLP cannot track? What in s3b's log separates the two?
 2. STOP or GO on s3b as described. If the residual stays ~0.05 at lambda 1000, the ONE next change: smooth the switch in the teacher (ramp over -1 ... -3 rad/s), zero W_CALF / W_TUCKX on teacher rows, or teacher with a larger fold so that half of it is enough (kfr 0.2 + fc)?
 3. Any reason lambda 1000 hurts the rows it should protect (value function, std, launch)?
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write --resume-last \
  --model gpt-6.2-sol --effort high < /tmp/claude_185_prompt.txt > 185_codex_run.log 2>&1
echo "codex exit $?" >> 185_codex_run.log
tail -2 185_codex_run.log
python codex_usage.py 2>&1 | tail -2
