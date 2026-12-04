#!/usr/bin/env bash
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\260_brief_hw5_plan.md and do exactly what it asks. All files to read are listed in the brief. Write D:\\inter iit\\collab\\260_codex_reply.md early in the turn; do not end the turn without that file."; echo; cat 260_brief_hw5_plan.md; } > /tmp/claude_260_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_260_prompt.txt > 260_codex_run.log 2>&1
echo "codex exit $?" >> 260_codex_run.log
tail -2 260_codex_run.log | cut -c1-220
python codex_usage.py 2>&1 | tail -2
