#!/usr/bin/env bash
# Codex 209 (3 Dec): obstacle group on m16g. Brief = 209_claude_obstacles_m16g.md
# model: gpt-6.2-astra high (the standing default)
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\209_claude_obstacles_m16g.md and do exactly what it asks. Write D:\\inter iit\\collab\\209_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 209_claude_obstacles_m16g.md; } > /tmp/claude_209_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_209_prompt.txt > 209_codex_run.log 2>&1
echo "codex exit $?" >> 209_codex_run.log
tail -2 209_codex_run.log | cut -c1-220
ls -la 209_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
