#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q TEACHER_DONE speed/teacher_arpit_c6.txt 2>/dev/null; do
  sleep 20
  tmux has-session -t claude_um 2>/dev/null || break
done
cat speed/teacher_arpit_c6.txt; free -g | head -2; uptime
