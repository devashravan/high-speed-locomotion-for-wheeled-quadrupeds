#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_119_prompt.txt <<'EOF'
Read D:\inter iit\collab\119_claude_objB1c.md, D:\inter iit\collab\tools\patch_objb1c.py, D:\inter iit\collab\tools\b1_run.sh, and the code they touch in D:\inter iit\own-fast\xterra_loco\mjlab\rl (joint_bc.py, estimator.py), then answer the three questions in D:\inter iit\collab\119_codex_reply.md, under 300 words. Facts only from the files; argue where you disagree. Do not edit any code.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_119_prompt.txt > 119_codex_run.log 2>&1
echo "codex exit $?" >> 119_codex_run.log
python codex_usage.py >> 119_codex_run.log 2>&1
tail -4 119_codex_run.log
