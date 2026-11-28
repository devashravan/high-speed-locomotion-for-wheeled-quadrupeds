#!/usr/bin/env bash
cd $HOME/claude_stab
pkill -f "tools/h_ablate.sh $1" 2>/dev/null
bash tools/h_ablate.sh $1 ckpt/pkg_$1_c70/model_jit.pt ${2:-12}
cat speed/hab_$1/table.txt
