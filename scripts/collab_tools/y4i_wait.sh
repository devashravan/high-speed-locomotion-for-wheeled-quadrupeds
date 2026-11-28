#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q -E "Y4_STEP1I_DONE|BUILD FAILED" speed/y4_step1i.txt 2>/dev/null; do
  sleep 30
  tmux has-session -t claude_y4i 2>/dev/null || break
done
cat speed/y4_step1i.txt
