#!/usr/bin/env bash
# Codex 202 (1 Dec): review of the L1 launch-run code.
# the team lead 1 Dec: "u can also ask gpt sol extra high effort" -> gpt-6.2-sol, effort xhigh. Brief = 202_claude_l1_code_review.md
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\202_claude_l1_code_review.md and do exactly what it asks. Write D:\\inter iit\\collab\\202_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 202_claude_l1_code_review.md; } > /tmp/claude_202_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-sol --effort xhigh < /tmp/claude_202_prompt.txt > 202_codex_run.log 2>&1
echo "codex exit $?" >> 202_codex_run.log
tail -2 202_codex_run.log | cut -c1-220
ls -la 202_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
