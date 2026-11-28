#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_114_prompt.txt <<'EOF'
Read D:\inter iit\collab\114_claude_objB_step1a.md and D:\inter iit\collab\tools\patch_pushho.py, then answer the four questions in D:\inter iit\collab\114_codex_reply.md, under 500 words. Facts only from those files and the files they name; argue where you disagree. Objective B only.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_114_prompt.txt > 114_codex_run.log 2>&1
echo "codex exit $?" >> 114_codex_run.log
python codex_usage.py >> 114_codex_run.log 2>&1
tail -4 114_codex_run.log
