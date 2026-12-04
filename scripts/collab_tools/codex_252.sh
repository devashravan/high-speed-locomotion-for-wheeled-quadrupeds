#!/usr/bin/env bash
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\252_brief_wheel_hinge.md and do exactly what it asks. Sources: D:\\inter iit\\collab\\obj5\\patch_m29.py, patch_m32.py, m29src\\joint_bc.py. Write D:\\inter iit\\collab\\252_codex_reply.md early in the turn; do not end the turn without that file."; echo; cat 252_brief_wheel_hinge.md; } > /tmp/claude_252_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_252_prompt.txt > 252_codex_run.log 2>&1
echo "codex exit $?" >> 252_codex_run.log
tail -2 252_codex_run.log | cut -c1-220
python codex_usage.py 2>&1 | tail -2
