#!/usr/bin/env bash
cd $HOME/claude_stab
date +%H:%M; tmux ls 2>/dev/null | grep claude
echo "--- a1d: $(grep -c 'Learning iteration' a1d.log) of 300 updates; $(grep 'a1d exit' a1d.log | tail -1)"
$HOME/venvs/dhav/bin/python tools/a1_curves.py a1d.log 40 2>/dev/null | cut -c1-64
grep -E "^a1d_[0-9]+ +\||^a1d_[0-9]+ +(dash0|push3)" speed/a1_a1d.txt 2>/dev/null
echo "--- teammate B"
cat speed/teacher_arpit_c6.txt 2>/dev/null
df -h ~ | tail -1
