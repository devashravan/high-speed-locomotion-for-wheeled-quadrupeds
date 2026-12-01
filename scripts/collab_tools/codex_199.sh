#!/usr/bin/env bash
# Codex 199 (1 Dec): review of the Mars screen + copy-run recipe for m15.
# the team lead 1 Dec: "u can also ask gpt sol extra high effort" -> gpt-6.2-sol, effort xhigh. Brief = 199_claude_m15_screen.md
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\199_claude_m15_screen.md and do exactly what it asks. Write D:\\inter iit\\collab\\199_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 199_claude_m15_screen.md; } > /tmp/claude_199_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-sol --effort xhigh < /tmp/claude_199_prompt.txt > 199_codex_run.log 2>&1
echo "codex exit $?" >> 199_codex_run.log
tail -2 199_codex_run.log | cut -c1-220
ls -la 199_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
