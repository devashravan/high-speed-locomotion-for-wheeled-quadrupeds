#!/usr/bin/env bash
# Codex 251 (4 Dec night): m31 +100 gap failure = teacher / parent blend; check the m32 hold-correction fix.
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\251_brief_blend.md and do exactly what it asks. Sources: D:\\inter iit\\collab\\obj5\\m29src\\joint_bc.py, D:\\inter iit\\collab\\obj5\\patch_m32.py, D:\\inter iit\\collab\\obj5\\m31src\\phase4_arm21s_env_cfg.py, wrappers kcap.py / kret.py / joff.py, result files zero5_*.json. Write D:\\inter iit\\collab\\251_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 251_brief_blend.md; } > /tmp/claude_251_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort high < /tmp/claude_251_prompt.txt > 251_codex_run.log 2>&1
echo "codex exit $?" >> 251_codex_run.log
tail -2 251_codex_run.log | cut -c1-220
ls -la 251_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
