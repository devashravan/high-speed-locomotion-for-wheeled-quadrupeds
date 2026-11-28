#!/usr/bin/env bash
# Where in the delay line did mid-speed tracking and the obstacle wheel gap regress? Tracking sweep + obstacle stance
# gate (E, FK wheel-centre min) on b1a_958, b1c_1027, b1d_1040. -> speed/regress_chk.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/regress_chk.txt; : > $OUT
for L in b1a_958 b1c_1027 b1d_1040; do
  J=$C/pkg_${L}_c70/model_jit.pt
  [ -f $J ] || { R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_${L%_*} | tail -1); mkdir -p $C/pkg_${L}_c70
                 cp $R/model_${L##*_}_jit.pt $J; cp -r $C/pkg_ys3_c70/params $C/pkg_${L}_c70/; }
  { echo "=== $L tracking"; $PY tools/speed_sweep.py speed/s0_sweep $L=$J 2>/dev/null | cut -c1-30 | sed -n '3,14p'
    echo "=== $L obstacle gate"; bash tools/stance_gate.sh $L $J 2>&1 | grep "^stance E"; } >> $OUT
done
echo REG_DONE >> $OUT; cat $OUT
