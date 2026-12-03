#!/usr/bin/env bash
# Codex 208 (3 Dec): plan for robustness on field grounds at speed. Brief = 208_claude_terrain_robustness.md
# model: gpt-6.2-astra high (the standing default)
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\208_claude_terrain_robustness.md and do exactly what it asks. Write D:\\inter iit\\collab\\208_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 208_claude_terrain_robustness.md; } > /tmp/claude_208_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_208_prompt.txt > 208_codex_run.log 2>&1
echo "codex exit $?" >> 208_codex_run.log
tail -2 208_codex_run.log | cut -c1-220
ls -la 208_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
