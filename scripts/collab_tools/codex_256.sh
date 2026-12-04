#!/usr/bin/env bash
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\256_brief_rough_speed.md and do exactly what it asks. Data and tools in D:\\inter iit\\collab\\obj5 (zero5_*.json, s2_report.py, blk_profile.py, q_report.py, m35_gates.py, x6qteach.py, patch_m3*.py, m35_setup.sh, m34src/*.py, tprobe2.txt) and D:\\inter iit\\rith-eval-local\\scripts\\_track_builder.py. Write D:\\inter iit\\collab\\256_codex_reply.md early in the turn; do not end the turn without that file."; echo; cat 256_brief_rough_speed.md; } > /tmp/claude_256_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_256_prompt.txt > 256_codex_run.log 2>&1
echo "codex exit $?" >> 256_codex_run.log
tail -2 256_codex_run.log | cut -c1-220
python codex_usage.py 2>&1 | tail -2
