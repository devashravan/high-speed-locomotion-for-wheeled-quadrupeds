#!/usr/bin/env bash
# Codex 205 (1 Dec): wheel motors off their limit in the sprint rule. Brief = 205_claude_wheel_limits.md
# model: gpt-6.2-astra high (the standing default)
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\205_claude_wheel_limits.md and do exactly what it asks. Write D:\\inter iit\\collab\\205_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 205_claude_wheel_limits.md; } > /tmp/claude_205_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_205_prompt.txt > 205_codex_run.log 2>&1
echo "codex exit $?" >> 205_codex_run.log
tail -2 205_codex_run.log | cut -c1-220
ls -la 205_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
