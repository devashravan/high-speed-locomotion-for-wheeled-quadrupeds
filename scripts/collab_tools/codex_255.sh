#!/usr/bin/env bash
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\255_brief_m35_review.md and do exactly what it asks. Data and tools in D:\\inter iit\\collab\\obj5 (zero5_*.json, q_report.py, pl_report.py, qref_vhat.py, x6qteach.py, build_q_teachers.sh, qdrop_offline.py, tprobe.txt, tprobe2.txt, mars_terrain_probe2.py, patch_m35.py, patch_m35b.py, m35_setup.sh, m34src/env_m34.py, m34src/bc_m34.py, m34src/t/e35.py, m34src/t/b35.py) and the 254 reply D:\\inter iit\\collab\\254_codex_reply.md. Write D:\\inter iit\\collab\\255_codex_reply.md early in the turn; do not end the turn without that file."; echo; cat 255_brief_m35_review.md; } > /tmp/claude_255_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_255_prompt.txt > 255_codex_run.log 2>&1
echo "codex exit $?" >> 255_codex_run.log
tail -2 255_codex_run.log | cut -c1-220
python codex_usage.py 2>&1 | tail -2
