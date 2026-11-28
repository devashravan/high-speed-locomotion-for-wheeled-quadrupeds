#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_132_prompt.txt <<'EOF'
Read D:\inter iit\collab\132_brief.md and the files it names (tools/substep_ana.txt, substep_eval.py, substep_ana.py, your 131 reply), then answer in D:\inter iit\collab\132_codex_reply.md (under 250 words, facts from files only). Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_132_prompt.txt > 132_codex_run.log 2>&1
echo "codex exit $?" >> 132_codex_run.log
tail -2 132_codex_run.log
