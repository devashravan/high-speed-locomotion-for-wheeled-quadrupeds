#!/usr/bin/env bash
# Codex 248 (4 Dec): m30 plan review. Brief = 248_brief_m30_plan.md
# model: gpt-6.2-astra high (the standing default)
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\248_brief_m30_plan.md and do exactly what it asks. Source copies: D:\\inter iit\\collab\\obj5\\m28src (env cfg + joint_bc), D:\\inter iit\\collab\\obj5\\fold_event.py, knee_speed.py, rt_rules.py; the training motor law is quoted in the brief. Write D:\\inter iit\\collab\\248_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 248_brief_m30_plan.md; } > /tmp/claude_248_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_248_prompt.txt > 248_codex_run.log 2>&1
echo "codex exit $?" >> 248_codex_run.log
tail -2 248_codex_run.log | cut -c1-220
ls -la 248_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
