#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_109_prompt.txt <<'EOF'
Read D:\inter iit\collab\109_claude_615_hard.md fully (the "RESULTS 1d / 1e" section supersedes the earlier "Running now" text). the team lead's hard rule: instantaneous peak vx above 6.15 m/s in the judge's sim, no matter what, and the policy must still be deployable. Answer its three questions, with ONE ranked path, in D:\inter iit\collab\109_codex_reply.md. Use web search for question 3 and cite links. Facts only; under 900 words.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_109_prompt.txt > 109_codex_run.log 2>&1
echo "codex exit $?" >> 109_codex_run.log
python codex_usage.py >> 109_codex_run.log 2>&1
tail -5 109_codex_run.log
