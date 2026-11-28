#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q "GATE_B_DONE" speed/gate_b.txt 2>/dev/null; do
  sleep 30
  tmux has-session -t claude_gateb 2>/dev/null || break
done
for L in f8b30c65 ys3c65; do echo "##### $L"; grep -v -E "noisy (min|max)|stance s3" speed/gate_final_$L.txt | cut -c1-330; done
cat speed/gate_b.txt
