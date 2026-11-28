#!/usr/bin/env bash
# Teacher A sweep h (26 Nov): stg_6 (T .5 h .06 k 1 kb 1 wd 1 wc 1.3 kv 1) walks off ~0.4 m at wz 0.5; vary period,
# lift, balance gain, sweep gain, yaw boost. params: T sw h k kb wd wc kv
cd $HOME/claude_stab
bash tools/st_sweep.sh h "0.4 1.0 0.06 1.0 1.0 1.0 1.3 1.0" "0.5 1.0 0.05 1.0 1.0 1.0 1.3 1.0" "0.5 1.0 0.06 1.0 2.0 1.0 1.3 1.0" \
  "0.5 1.0 0.06 2.0 1.0 1.0 1.3 1.0" "0.5 1.0 0.06 1.0 1.0 1.0 1.6 1.0" "0.45 1.0 0.055 1.0 1.5 1.0 1.4 1.5"
