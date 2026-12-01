#!/usr/bin/env bash
# Codex 192 (30 Nov): stability of the fast model under the flipped braking law, "at any cost".
# the team lead: "talk to codex gpt astra at extra high effort" -> gpt-6.2-astra, effort xhigh. Brief = 192_claude_stability_any_cost.md
cd "D:/inter iit/collab"
python codex_usage.py 2>&1 | tail -2
{ echo "Read D:\\inter iit\\collab\\192_claude_stability_any_cost.md and do exactly what it asks. Write D:\\inter iit\\collab\\192_codex_reply.md early in the turn and refine it; do not end the turn without that file."; echo; cat 192_claude_stability_any_cost.md; } > /tmp/claude_192_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write ${XT_CODEX_MODE:---fresh} \
  --model gpt-6.2-astra --effort xhigh < /tmp/claude_192_prompt.txt > 192_codex_run.log 2>&1
echo "codex exit $?" >> 192_codex_run.log
tail -2 192_codex_run.log | cut -c1-220
ls -la 192_codex_reply.md 2>&1 | cut -c1-120
python codex_usage.py 2>&1 | tail -2
