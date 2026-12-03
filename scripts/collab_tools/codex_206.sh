#!/usr/bin/env bash
# Codex 206 (2 Dec): from m15 to 6.8 m/s, joint-by-joint levers. Brief = 206_claude_m15_to_68.md
# model: gpt-6.2-astra high (the standing default)
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\206_claude_m15_to_68.md and do exactly what it asks. Write D:\\inter iit\\collab\\206_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 206_claude_m15_to_68.md; } > /tmp/claude_206_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_206_prompt.txt > 206_codex_run.log 2>&1
echo "codex exit $?" >> 206_codex_run.log
tail -2 206_codex_run.log | cut -c1-220
ls -la 206_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
