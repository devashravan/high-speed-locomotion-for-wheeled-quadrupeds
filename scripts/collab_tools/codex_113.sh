#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_113_prompt.txt <<'EOF'
Read D:\inter iit\collab\113_claude_objB_teachers.md and answer its five questions in D:\inter iit\collab\113_codex_reply.md, under 700 words. Facts only from that file and the files it names; argue where you disagree. Plan Objective B only.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_113_prompt.txt > 113_codex_run.log 2>&1
echo "codex exit $?" >> 113_codex_run.log
python codex_usage.py >> 113_codex_run.log 2>&1
tail -4 113_codex_run.log
