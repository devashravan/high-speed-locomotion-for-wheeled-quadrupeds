#!/usr/bin/env bash
# Codex 204 (1 Dec): football pitch model review + speed on the pitch.
# the team lead 1 Dec: "u can also ask gpt sol extra high effort" -> gpt-6.2-sol, effort xhigh. Brief = 204_claude_football.md
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\204_claude_football.md and do exactly what it asks. Write D:\\inter iit\\collab\\204_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 204_claude_football.md; } > /tmp/claude_204_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-sol --effort xhigh < /tmp/claude_204_prompt.txt > 204_codex_run.log 2>&1
echo "codex exit $?" >> 204_codex_run.log
tail -2 204_codex_run.log | cut -c1-220
ls -la 204_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
