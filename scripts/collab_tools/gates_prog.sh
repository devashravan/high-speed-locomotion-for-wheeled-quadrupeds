#!/usr/bin/env bash
cd $HOME/claude_stab
date +%H:%M
tmux ls 2>/dev/null | grep claude_gates
for L in tqwa750_c70 tqf769_c70 tqwa750_c60 tqf769_c60; do
  echo "##### $L"
  grep -E "^===|/93|selfcol|GATE_DONE" speed/gate_final_$L.txt 2>/dev/null
done
df -h ~ | tail -1
