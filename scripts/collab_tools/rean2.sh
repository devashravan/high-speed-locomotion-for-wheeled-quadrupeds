#!/usr/bin/env bash
# Reanalysis 2: steady COM-vs-footprint offset per PS COM case on bars (probe 1185 and 1076 screens), unloaded bars /
# flat sprint for both, vs outcome.
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab/rith; C=$HOME/claude_stab/ckpt; S=$HOME/claude_stab/speed; for L in p1185:$C/pkg_2026-11-27_14-20-03_c1p1_1185_c70/model_jit.pt b1d_1076:$C/pkg_b1d_1076_c70/model_jit.pt; do N=${L%%:*}; J=${L#*:}; echo "######## $N"; ~/venvs/dhav/bin/python ../tools/corner_tq.py $J "$S/c1s_$N/P__*__bars__s*" "$S/c1s_$N/L__l0__bars__s0" "$S/c1s_$N/F__flat__s0" 2>&1 | grep " at \|STEADY" | paste - - | sed -e "s/STEADY sat.*COM inside/| COM inside/" -e "s/  */ /g"; done' > rean2.txt 2>&1
grep -c . rean2.txt
