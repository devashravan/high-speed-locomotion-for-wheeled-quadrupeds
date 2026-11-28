#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q -E "Y4_STEP1D_DONE|BUILD FAILED" speed/y4_step1d.txt 2>/dev/null; do
  sleep 15
  tmux has-session -t claude_y4d 2>/dev/null || break
done
cat speed/y4_step1d.txt
