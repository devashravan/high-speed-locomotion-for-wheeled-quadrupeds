#!/usr/bin/env bash
# Codex 203 (1 Dec): m15l moved nothing - fix.
# the team lead 1 Dec: "u can also ask gpt sol extra high effort" -> gpt-6.2-sol, effort xhigh. Brief = 203_claude_l1_null.md
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\203_claude_l1_null.md and do exactly what it asks. Write D:\\inter iit\\collab\\203_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 203_claude_l1_null.md; } > /tmp/claude_203_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-sol --effort xhigh < /tmp/claude_203_prompt.txt > 203_codex_run.log 2>&1
echo "codex exit $?" >> 203_codex_run.log
tail -2 203_codex_run.log | cut -c1-220
ls -la 203_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
