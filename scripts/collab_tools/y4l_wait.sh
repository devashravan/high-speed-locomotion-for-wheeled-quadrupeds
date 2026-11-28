#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q -E "Y4_STEP1L_DONE|FAILED" speed/y4_step1l.txt 2>/dev/null; do
  sleep 20
  tmux has-session -t claude_y4l 2>/dev/null || break
done
cat speed/y4_step1l.txt
