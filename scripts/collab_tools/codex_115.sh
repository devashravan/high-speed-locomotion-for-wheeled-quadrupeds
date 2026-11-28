#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_115_prompt.txt <<'EOF'
Read D:\inter iit\collab\115_claude_objB_delay_design.md (and 114_claude_objB_step1a.md, 114_codex_reply.md for context), then answer its three questions in D:\inter iit\collab\115_codex_reply.md, under 450 words. Facts only from those files and the files they name; argue where you disagree. Objective B only.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_115_prompt.txt > 115_codex_run.log 2>&1
echo "codex exit $?" >> 115_codex_run.log
python codex_usage.py >> 115_codex_run.log 2>&1
tail -4 115_codex_run.log
