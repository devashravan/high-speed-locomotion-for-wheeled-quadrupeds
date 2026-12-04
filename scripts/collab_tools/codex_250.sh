#!/usr/bin/env bash
# Codex 250 (4 Dec night): motor rules vs wheel gap at the teacher level; m31 gap handling. Brief = 250_brief_gap_conflict.md
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\250_brief_gap_conflict.md and do exactly what it asks. Tools, wrappers and logs are in D:\\inter iit\\collab\\obj5 (kcap.py, kret.py, wcap.py, x6teach.py, rt_rules.py, gap_where.py, patch_m31.py, m31_setup.sh, zero5_tr_*.json, rt_runs/<arm>/subon_w<W>_l<L>_s<seed>/). If you run evaluator tests, write their outputs under D:\\inter iit\\collab\\obj5\\rt_runs\\codex250_<name>\\ so I can verify them. Write D:\\inter iit\\collab\\250_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 250_brief_gap_conflict.md; } > /tmp/claude_250_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_250_prompt.txt > 250_codex_run.log 2>&1
echo "codex exit $?" >> 250_codex_run.log
tail -2 250_codex_run.log | cut -c1-220
ls -la 250_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
