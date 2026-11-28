#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_131_prompt.txt <<'EOF'
Read D:\inter iit\collab\131_brief.md and the files it names, then answer its questions in D:\inter iit\collab\131_codex_reply.md (under 350 words, facts from files only). Do not edit other files.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_131_prompt.txt > 131_codex_run.log 2>&1
echo "codex exit $?" >> 131_codex_run.log
tail -2 131_codex_run.log
