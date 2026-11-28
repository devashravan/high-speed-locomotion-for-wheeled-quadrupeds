#!/usr/bin/env bash
# Teacher A with W3B seeing the real yaw command (wc) - sweep e (26 Nov).
cd $HOME/claude_stab
bash tools/st_sweep.sh e "0.6 1.0 0.05 1.0 0.5 1.0 1.0" "0.6 1.0 0.05 0.0 0.5 1.0 1.0" "0.6 1.0 0.05 1.0 0.5 0.0 1.0" \
  "0.8 1.0 0.05 1.0 0.5 1.0 1.0" "0.6 1.0 0.05 1.0 0.5 1.0 0.5" "0.6 0.8 0.04 1.0 0.5 1.0 1.0"
