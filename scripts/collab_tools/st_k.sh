#!/usr/bin/env bash
# Teacher sweep k (26 Nov, ChatGPT Round 94 items 3.2 / 4.3): inner-rear lift multiplier ir (RL for wz > 0, RR for
# wz < 0) and the missing A4a (k 1.5, wc 1.1). params: T sw h k kb wd wc kv vmax ir
cd $HOME/claude_stab
bash tools/st_sweep.sh k "0.4 1.0 0.06 1.5 1.0 1.0 1.3 1.0 0.5 1.0" "0.4 1.0 0.06 1.5 1.0 1.0 1.3 1.0 0.5 1.17" \
  "0.4 1.0 0.06 1.5 1.0 1.0 1.3 1.0 0.5 1.33" "0.4 1.0 0.06 1.5 1.0 1.0 1.3 1.0 0.5 1.5" \
  "0.4 1.0 0.06 1.5 1.0 1.0 1.1 1.0 0.5 1.0" "0.4 1.0 0.06 1.5 1.0 1.0 1.1 1.0 0.5 1.33"
