#!/usr/bin/env bash
cd $HOME/claude_stab
date +%H:%M; tmux ls 2>/dev/null | grep claude
cat speed/gate_b.txt
for L in f8b30c65 ys3c65; do
  echo "##### $L"
  grep -E "^===|/93|fails:|selfcol|stance E|stance s1 (official|noisy n)|GATE_DONE" speed/gate_final_$L.txt | cut -c1-330
done
