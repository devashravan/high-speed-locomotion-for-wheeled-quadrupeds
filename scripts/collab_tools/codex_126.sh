#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_126_prompt.txt <<'EOF'
the team lead approved building C1. Read D:\inter iit\collab\126_brief.md (the full spec) and follow it exactly: write D:\inter iit\collab\tools\patch_objc1.py and D:\inter iit\collab\tools\c1_go.sh, and D:\inter iit\collab\126_codex_reply.md. Build against the Mars sources copied in D:\inter iit\collab\mars_src\ (dhav1w, mdp, joint_bc.py) and the existing patches D:\inter iit\collab\tools\patch_objb1.py, patch_objb1b.py, patch_objb1c.py, patch_objb3.py, b1_run.sh, b3b_go.sh. mjlab is installed in the Mars venv only; for mjlab APIs read the copies referenced in your earlier replies or say what you assumed. Make patch_objc1.py syntax-check with python -m py_compile, and if possible run its string blocks through compile() too. Do not edit any other file.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_126_prompt.txt > 126_codex_run.log 2>&1
echo "codex exit $?" >> 126_codex_run.log
python codex_usage.py >> 126_codex_run.log 2>&1
tail -4 126_codex_run.log
