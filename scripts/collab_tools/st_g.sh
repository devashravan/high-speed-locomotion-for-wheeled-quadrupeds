#!/usr/bin/env bash
# Teacher A + real command + drift feedback (26 Nov), around stf_6. params: T sw h k kb wd wc kv
cd $HOME/claude_stab
bash tools/st_sweep.sh g "0.6 1.0 0.07 1.0 1.0 1.0 1.3 0.5" "0.6 1.0 0.07 1.0 1.0 1.0 1.3 1.0" "0.6 1.0 0.07 1.0 1.0 1.0 1.3 2.0" \
  "0.6 1.0 0.07 1.0 1.0 1.0 1.5 1.0" "0.6 1.0 0.06 1.0 1.0 1.0 1.4 1.0" "0.5 1.0 0.06 1.0 1.0 1.0 1.3 1.0"
