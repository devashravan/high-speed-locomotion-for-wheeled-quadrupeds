#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_120_prompt.txt <<'EOF'
Read D:\inter iit\collab\120_claude_objB2.md and D:\inter iit\collab\tools\patch_objb2.py (context: 115-119 briefs and replies; code in D:\inter iit\own-fast\xterra_loco; evaluator D:\inter iit\rith-eval-local\scripts\eval_scenario_dhav1w.py), then answer the four questions in D:\inter iit\collab\120_codex_reply.md, under 400 words. Facts only from the files; argue where you disagree. Do not edit any code.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_120_prompt.txt > 120_codex_run.log 2>&1
echo "codex exit $?" >> 120_codex_run.log
python codex_usage.py >> 120_codex_run.log 2>&1
tail -4 120_codex_run.log
