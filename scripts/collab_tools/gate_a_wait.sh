#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q -E "GATE_A_DONE|BUILD FAILED" speed/gate_a.txt 2>/dev/null; do
  sleep 30
  tmux has-session -t claude_gatea 2>/dev/null || break
done
cat speed/gate_a.txt
for L in a3c8g a3c10g ys3c70; do echo "##### $L"; cat speed/gate_final_$L.txt; done
