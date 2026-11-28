#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_110_prompt.txt <<'EOF'
Read D:\inter iit\collab\110_claude_cap_and_speed.md and answer its three questions in D:\inter iit\collab\110_codex_reply.md, under 600 words. Facts only; argue where you disagree.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_110_prompt.txt > 110_codex_run.log 2>&1
echo "codex exit $?" >> 110_codex_run.log
python codex_usage.py >> 110_codex_run.log 2>&1
tail -4 110_codex_run.log
