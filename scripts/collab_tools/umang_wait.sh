#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q UMANG_DONE speed/umang_a10.txt 2>/dev/null; do
  sleep 20
  tmux has-session -t claude_um 2>/dev/null || break
done
cat speed/umang_a10.txt
