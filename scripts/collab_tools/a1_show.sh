#!/usr/bin/env bash
cd $HOME/claude_stab
date +%H:%M; tmux ls 2>/dev/null | grep claude_a1
$HOME/venvs/dhav/bin/python tools/a1_curves.py a1.log ${1:-5}
echo "#### checkpoint tests so far"
cat speed/a1_a1.txt
