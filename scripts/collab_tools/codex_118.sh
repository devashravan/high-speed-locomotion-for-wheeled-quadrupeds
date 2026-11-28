#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_118_prompt.txt <<'EOF'
Read D:\inter iit\collab\118_claude_objB1b_code.md and D:\inter iit\collab\tools\patch_objb1b.py (context: 117 brief and reply in the same folder; code in D:\inter iit\own-fast\xterra_loco), then answer the three questions in D:\inter iit\collab\118_codex_reply.md, under 300 words. Facts only from the files; argue where you disagree. Do not edit any code.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_118_prompt.txt > 118_codex_run.log 2>&1
echo "codex exit $?" >> 118_codex_run.log
python codex_usage.py >> 118_codex_run.log 2>&1
tail -4 118_codex_run.log
