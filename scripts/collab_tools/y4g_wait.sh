#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q -E "Y4_STEP1G_DONE|BUILD FAILED" speed/y4_step1g.txt 2>/dev/null; do
  sleep 20
  tmux has-session -t claude_y4g 2>/dev/null || break
done
cat speed/y4_step1g.txt
