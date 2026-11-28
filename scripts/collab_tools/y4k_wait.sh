#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q -E "Y4_STEP1K_DONE|FAILED" speed/y4_step1k.txt 2>/dev/null; do
  sleep 20
  tmux has-session -t claude_y4k 2>/dev/null || break
done
cat speed/y4_step1k.txt
