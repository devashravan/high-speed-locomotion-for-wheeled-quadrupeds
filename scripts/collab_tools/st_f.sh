#!/usr/bin/env bash
# Teacher A + real command, refinements around ste_1 (26 Nov): yaw-command boost wc, lift height, period, sweep gain.
# params: T sw h k kb wd wc
cd $HOME/claude_stab
bash tools/st_sweep.sh f "0.6 1.0 0.05 1.0 0.5 1.0 1.5" "0.6 1.0 0.07 1.0 0.5 1.0 1.0" "0.6 1.0 0.07 1.0 0.5 1.0 1.5" \
  "0.5 1.0 0.06 1.0 0.5 1.0 1.3" "0.6 1.0 0.07 1.5 0.5 1.0 1.3" "0.6 1.0 0.07 1.0 1.0 1.0 1.3"
