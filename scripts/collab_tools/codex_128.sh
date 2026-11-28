#!/usr/bin/env bash
cd "D:/inter iit/collab"
cat > /tmp/claude_128_prompt.txt <<'EOF'
I applied your 127 must-fixes. Check them in the current D:\inter iit\collab\tools\patch_objc1.py (_c1_clear_spawn_latches, _c1_b1_contact wrapping b1_contact, _c1_calf_hip, _c1_tracking_levels / _c1_launch_levels filters, the patch() replace-installed-block logic), c1_go.sh (&&), c1_screen.sh (case registry, missing-output exit, done.txt only when complete), c1_watch.sh (labels ${R##*/}_$M, failure exits, numbered checkpoints with matching JIT), c1_sum.py (no [::2]). Write D:\inter iit\collab\128_codex_reply.md under 150 words: GO or NO-GO, and any remaining must-fix with file:line. Do not edit any other file.
EOF
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write \
  --model gpt-6.2-sol --effort high < /tmp/claude_128_prompt.txt > 128_codex_run.log 2>&1
echo "codex exit $?" >> 128_codex_run.log
tail -2 128_codex_run.log
