#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q WATCH_DONE speed/a1_a1d.txt 2>/dev/null; do
  sleep 30
  tmux has-session -t claude_a1dw 2>/dev/null || break
done
grep -E "Traceback|a1d exit" a1d.log | tail -2
$HOME/venvs/dhav/bin/python tools/a1_curves.py a1d.log 20 | cut -c1-64
grep -E "^a1d_[0-9]+ +\||^a1d_[0-9]+ +(dash0|push3)|^  (2\.50|3\.50|4\.50|5\.00|6\.00) |wz[+-]" speed/a1_a1d.txt
df -h ~ | tail -1
