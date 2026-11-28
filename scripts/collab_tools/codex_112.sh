#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_112_prompt.txt <<'EOF'
Read D:\inter iit\collab\112_claude_a1_result.md (the code is at the end of D:\inter iit\own-fast\xterra_loco\mjlab\rl\relabel_bc.py, class KneeGuardBCPPO, and D:\inter iit\collab\tools\patch_obja1c.py). Answer its two questions in D:\inter iit\collab\112_codex_reply.md, under 300 words.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_112_prompt.txt > 112_codex_run.log 2>&1
echo "codex exit $?" >> 112_codex_run.log
python codex_usage.py >> 112_codex_run.log 2>&1
tail -4 112_codex_run.log
