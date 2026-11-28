#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q "DER_SENS_DONE" speed/der_sens.txt 2>/dev/null; do
  sleep 20
  tmux has-session -t claude_ds 2>/dev/null || break
done
cat speed/der_sens.txt
