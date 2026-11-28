#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_108_prompt.txt <<'EOF'
Read D:\inter iit\collab\DISCORD_REREAD_26NOV.md and then D:\inter iit\collab\108_claude_order_final.md. Answer its section 3 briefly (under 500 words) in D:\inter iit\collab\108_codex_reply.md. Facts only; no plans beyond Objective A.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_108_prompt.txt > 108_codex_run.log 2>&1
echo "codex exit $?" >> 108_codex_run.log
python codex_usage.py >> 108_codex_run.log 2>&1
tail -5 108_codex_run.log
