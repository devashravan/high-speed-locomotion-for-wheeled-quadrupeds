#!/usr/bin/env bash
# Teacher sweep j (26 Nov): less skid, more stepping-driven yaw: larger stance sweep k, smaller W3B yaw boost wc.
# params: T sw h k kb wd wc kv  (vmax 0.5 default)
cd $HOME/claude_stab
bash tools/st_sweep.sh j "0.4 1.0 0.06 2.0 1.0 1.0 1.3 1.0" "0.4 1.0 0.06 2.5 1.0 1.0 1.3 1.0" "0.4 1.0 0.06 2.0 1.0 1.0 1.1 1.0" \
  "0.4 1.0 0.06 3.0 1.0 1.0 1.0 1.0" "0.4 1.0 0.07 2.0 1.0 1.0 1.3 1.0" "0.35 1.0 0.06 1.5 1.0 1.0 1.3 1.0"
