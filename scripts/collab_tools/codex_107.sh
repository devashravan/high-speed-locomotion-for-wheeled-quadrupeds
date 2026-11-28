#!/usr/bin/env bash
# Send 107 (objectives, re-read, derating research, order) to Codex (gpt-6.2-sol, high), cwd collab.
cd "D:/inter iit/collab"
cat > /tmp/claude_107_prompt.txt <<'EOF'
Read D:\inter iit\collab\107_claude_objectives_order.md and do its section 2 (jobs A, B, C) carefully. You have web search: use it for job B and cite links. Write the full answer to D:\inter iit\collab\107_codex_reply.md. Facts only: every number must come from a file or a cited source; write "not measured" or "unknown" otherwise. Do not plan beyond Objective A.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_107_prompt.txt > 107_codex_run.log 2>&1
echo "codex exit $?" >> 107_codex_run.log
python codex_usage.py >> 107_codex_run.log 2>&1
tail -6 107_codex_run.log
