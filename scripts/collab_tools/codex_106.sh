#!/usr/bin/env bash
# Send 106 (facts + corrections) to Codex (gpt-6.2-sol, high), cwd collab.
cd "D:/inter iit/collab"
cat > /tmp/claude_106_prompt.txt <<'EOF'
Read D:\inter iit\collab\106_claude_facts_all_models.md (facts for every model with sources, and corrections to my earlier numbers, including the power totals you flagged). Answer its section 5 in D:\inter iit\collab\106_codex_reply.md. Keep it short. Use only numbers from the files; say "not measured" where there is none.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_106_prompt.txt > 106_codex_run.log 2>&1
echo "codex exit $?" >> 106_codex_run.log
python codex_usage.py >> 106_codex_run.log 2>&1
tail -6 106_codex_run.log
