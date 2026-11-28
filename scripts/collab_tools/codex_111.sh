#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_111_prompt.txt <<'EOF'
Read D:\inter iit\collab\111_claude_a1_review.md and review the code it points to. Answer in D:\inter iit\collab\111_codex_reply.md, under 400 words. Be concrete: file and line for any bug.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_111_prompt.txt > 111_codex_run.log 2>&1
echo "codex exit $?" >> 111_codex_run.log
python codex_usage.py >> 111_codex_run.log 2>&1
tail -4 111_codex_run.log
