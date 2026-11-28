#!/usr/bin/env bash
# Teacher A sweep i (26 Nov) around sth_1 (T .4 sw 1 h .06 k 1 kb 1 wd 1 wc 1.3 kv 1: yaw 85-99 %, drift 0.04-0.19 m,
# all four legs stepping, scrub 0.09-0.11, roll <= 5). params: T sw h k kb wd wc kv
cd $HOME/claude_stab
bash tools/st_sweep.sh i "0.35 1.0 0.06 1.0 1.0 1.0 1.3 1.0" "0.4 1.0 0.06 1.5 1.0 1.0 1.3 1.0" "0.4 1.0 0.06 1.0 1.0 1.0 1.3 1.5" \
  "0.4 1.0 0.05 1.0 1.0 1.0 1.3 1.0" "0.4 1.0 0.06 1.0 1.5 1.0 1.2 1.0" "0.3 1.0 0.05 1.0 1.0 1.0 1.3 1.0"
