#!/usr/bin/env bash
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\253_brief_front_ext.md and do exactly what it asks. Sources and tools in D:\\inter iit\\collab\\obj5 (patch_m34.py, patch_m30.py, dip_actions.py, front_ext_scan.py, kret.py, rt_runs/). Write D:\\inter iit\\collab\\253_codex_reply.md early in the turn; do not end the turn without that file."; echo; cat 253_brief_front_ext.md; } > /tmp/claude_253_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_253_prompt.txt > 253_codex_run.log 2>&1
echo "codex exit $?" >> 253_codex_run.log
tail -2 253_codex_run.log | cut -c1-220
python codex_usage.py 2>&1 | tail -2
