#!/usr/bin/env bash
# Objective A, step 1c (no training): finer calf caps on frozen YS3-620 cap 7.0 + W0, to find the speed / stop-margin curve.
#   w0c87 / w0c89 / w0c91 = W0 + calf target <= -0.87 / -0.89 / -0.91 rad (stop at -0.86; K1 was -0.94)
# Evals: 100 m dash (6 seeds), stop_eval (dash empty / 10 kg / turn x derating off / on). -> speed/y4_step1c.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/y4_step1c.txt; T=y4c
B=$C/pkg_ys3_c70
: > $OUT
mk() {
  P=$C/pkg_y4_$1; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt 0.10 measured wheels 0 $2 > /dev/null
  [ -f $P/model_jit.pt ] || { echo "BUILD FAILED $1" >> $OUT; exit 1; }
}
mk w0c87 -0.87
mk w0c89 -0.89
mk w0c91 -0.91
L="w0c87 w0c89 w0c91"
A=""; for v in $L; do A="$A $v=$C/pkg_y4_$v/model_jit.pt"; done
rm -rf speed/${T}_s0 speed/${T}_stops
echo "=== $(date +%H:%M) 100 m dash cap 7 (6 seeds)" >> $OUT
$PY tools/s0_eval.py speed/${T}_s0 $A 2>/dev/null >> $OUT
echo "=== $(date +%H:%M) stop check (derating off / on)" >> $OUT
$PY tools/stop_eval.py speed/${T}_stops $A 2>/dev/null | grep -v "turn " | cut -c1-235 >> $OUT
echo "=== heat-relevant torque" >> $OUT
$PY tools/thermal_table.py $(for v in $L; do echo -n "$v=speed/${T}_stops/${v}_dash0_d0_s* "; done) 2>&1 | grep -E "label|thigh|calf" >> $OUT
echo "Y4_STEP1C_DONE $(date +%H:%M)" >> $OUT
cat $OUT
