#!/usr/bin/env bash
cd $HOME/claude_stab
until [ -f speed/night_chain.done ]; do
  sleep 15
  tmux has-session -t claude_chain 2>/dev/null || break
done
cat speed/y4_step1f.txt
echo; echo "#################### DONOR AUDIT"
cat speed/donor_audit.txt
