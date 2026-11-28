#!/usr/bin/env bash
# Wait for gate_go.sh to finish (or its tmux session to vanish), then print the summaries.
cd $HOME/claude_stab
until grep -q GATES_ALL_DONE speed/gate_go.txt 2>/dev/null; do
  sleep 30
  tmux has-session -t claude_gates 2>/dev/null || break
done
cat speed/gate_go.txt
for L in tqwa750_c70 tqf769_c70 tqwa750_c60 tqf769_c60; do echo "##### $L"; cat speed/gate_final_$L.txt; done
