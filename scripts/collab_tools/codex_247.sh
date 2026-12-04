#!/usr/bin/env bash
# Codex 247 (4 Dec): m29 stage 1 calf-hip fold = braking-law gap. Brief = 247_brief_brake_gap.md
# model: gpt-6.2-astra high (the standing default)
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\247_brief_brake_gap.md and do exactly what it asks. Source copies: D:\\inter iit\\collab\\obj5\\m28src (env cfg + joint_bc), D:\\inter iit\\collab\\obj5\\fold_event.py, knee_speed.py, rt_rules.py; the training motor law is quoted in the brief. Write D:\\inter iit\\collab\\247_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 247_brief_brake_gap.md; } > /tmp/claude_247_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_247_prompt.txt > 247_codex_run.log 2>&1
echo "codex exit $?" >> 247_codex_run.log
tail -2 247_codex_run.log | cut -c1-220
ls -la 247_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
