#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q -E "Y4_STEP1B_DONE|BUILD FAILED" speed/y4_step1b.txt 2>/dev/null; do
  sleep 15
  tmux has-session -t claude_y4b 2>/dev/null || break
done
bash tools/y4b_show.sh
