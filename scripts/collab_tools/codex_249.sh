#!/usr/bin/env bash
# Codex 249 (4 Dec night): stage 2 design (motor rules, wheel gap, training folds). Brief = 249_brief_stage2_rules.md
# model: gpt-6.2-astra high (the standing default)
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\249_brief_stage2_rules.md and do exactly what it asks. Tools and logs are in D:\\inter iit\\collab\\obj5 (kcap.py, wcap.py, rt_rules.py, knee_sat_hist.py, gap_where.py, m30src/phase4_arm21s_env_cfg.py, m28src/joint_bc.py, rt_runs/<arm>/subon_w<W>_l<L>_s<seed>/ physics logs). Write D:\\inter iit\\collab\\249_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 249_brief_stage2_rules.md; } > /tmp/claude_249_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_249_prompt.txt > 249_codex_run.log 2>&1
echo "codex exit $?" >> 249_codex_run.log
tail -2 249_codex_run.log | cut -c1-220
ls -la 249_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
