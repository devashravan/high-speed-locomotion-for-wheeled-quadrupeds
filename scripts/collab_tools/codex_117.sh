#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_117_prompt.txt <<'EOF'
Read D:\inter iit\collab\117_claude_objB1_result.md (context: 115, 116 briefs and replies in the same folder), then answer its three questions in D:\inter iit\collab\117_codex_reply.md, under 400 words. Facts only from those files and the code they name (D:\inter iit\own-fast\xterra_loco); argue where you disagree. Do not edit any code.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_117_prompt.txt > 117_codex_run.log 2>&1
echo "codex exit $?" >> 117_codex_run.log
python codex_usage.py >> 117_codex_run.log 2>&1
tail -4 117_codex_run.log
