#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_121_prompt.txt <<'EOF'
Read D:\inter iit\collab\121_claude_objB_h_ablation.md (context: 115-120 briefs/replies; code in D:\inter iit\own-fast\xterra_loco and D:\inter iit\collab\tools; evaluator D:\inter iit\rith-eval-local\scripts), then answer its three questions in D:\inter iit\collab\121_codex_reply.md, under 300 words. Facts only from the files; argue where you disagree. Do not edit any code.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_121_prompt.txt > 121_codex_run.log 2>&1
echo "codex exit $?" >> 121_codex_run.log
python codex_usage.py >> 121_codex_run.log 2>&1
tail -4 121_codex_run.log
