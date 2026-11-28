#!/usr/bin/env bash
cd $HOME/claude_stab
date +%H:%M; tmux ls 2>/dev/null | grep claude_gatea
cat speed/gate_a.txt
for L in a3c8g a3c10g ys3c70; do
  echo "##### $L"
  grep -E "^===|stance s1 (official|noisy n)|stance E|/93|selfcol|GATE_DONE" speed/gate_final_$L.txt 2>/dev/null | cut -c1-330
done
