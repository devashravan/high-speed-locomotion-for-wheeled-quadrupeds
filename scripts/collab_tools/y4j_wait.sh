#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q -E "Y4_STEP1J_DONE|FAILED" speed/y4_step1j.txt 2>/dev/null; do
  sleep 30
  tmux has-session -t claude_y4j 2>/dev/null || break
done
cat speed/y4_step1j.txt
