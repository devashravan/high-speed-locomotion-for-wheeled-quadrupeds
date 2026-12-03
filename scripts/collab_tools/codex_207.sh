#!/usr/bin/env bash
# Codex 207 (2 Dec): design training run m16 toward ~7 m/s. Brief = 207_claude_option2_7ms.md
# model: gpt-6.2-astra high (the standing default)
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\207_claude_option2_7ms.md and do exactly what it asks. Write D:\\inter iit\\collab\\207_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 207_claude_option2_7ms.md; } > /tmp/claude_207_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_207_prompt.txt > 207_codex_run.log 2>&1
echo "codex exit $?" >> 207_codex_run.log
tail -2 207_codex_run.log | cut -c1-220
ls -la 207_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
