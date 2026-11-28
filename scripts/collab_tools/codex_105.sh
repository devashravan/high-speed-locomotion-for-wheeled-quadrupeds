#!/usr/bin/env bash
# Send brief 105 to Codex (gpt-6.2-sol, high), cwd collab so --write is limited to that folder.
cd "D:/inter iit/collab"
python codex_usage.py > 105_codex_usage_before.txt 2>&1
cat > /tmp/claude_105_prompt.txt <<'EOF'
Read D:\inter iit\collab\105_claude_brief_y4.md and do exactly what it asks. Write your full answer to D:\inter iit\collab\105_codex_reply.md (you may write only in this collab folder).
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_105_prompt.txt > 105_codex_run.log 2>&1
echo "codex exit $?" >> 105_codex_run.log
python codex_usage.py >> 105_codex_run.log 2>&1
tail -8 105_codex_run.log
