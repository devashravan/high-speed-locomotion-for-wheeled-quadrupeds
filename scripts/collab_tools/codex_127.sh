#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_127_prompt.txt <<'EOF'
C1 pre-launch check. Read D:\inter iit\collab\127_brief.md, then the current D:\inter iit\collab\tools\patch_objc1.py, c1_go.sh, c1_screen.sh, c1_sum.py, c1_watch.sh (and mars_src / joint_bc.py as needed for the BC-mask question). Write D:\inter iit\collab\127_codex_reply.md, under 300 words: GO or NO-GO, then each must-fix with file:line and the exact change, then answers to questions (1)-(3). Facts from the files only. Do not edit any file except the reply.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_127_prompt.txt > 127_codex_run.log 2>&1
echo "codex exit $?" >> 127_codex_run.log
python codex_usage.py >> 127_codex_run.log 2>&1
tail -4 127_codex_run.log
