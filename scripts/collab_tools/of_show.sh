#!/usr/bin/env bash
# Local, read-only: what origin/main says about the submission folder (export_final.py, README lines on final_weights).
cd "/d/inter iit/own-fast" || exit 1
git fetch -q origin main 2>/dev/null
mkdir -p /tmp/claude_of
git show origin/main:scripts/export_final.py > /tmp/claude_of/export_final.py 2>/dev/null && wc -l /tmp/claude_of/export_final.py
git show origin/main:README.md > /tmp/claude_of/README_main.md 2>/dev/null
grep -n "final_weights\|export_final\|weights only\|TorchScript" /tmp/claude_of/README_main.md | cut -c1-220 | head -24
echo "--- submission on origin/main:"; git ls-tree --name-only origin/main submission/ 2>/dev/null
cp /tmp/claude_of/export_final.py "/d/inter iit/collab/tools/_main_export_final.py" 2>/dev/null
cp /tmp/claude_of/README_main.md "/d/inter iit/collab/tools/_main_README.md" 2>/dev/null
