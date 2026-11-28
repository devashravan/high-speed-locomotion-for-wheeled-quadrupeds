#!/usr/bin/env bash
# Objective A, step 1b (no training): calf straight-stop caps on frozen YS3-620 cap 7.0 with the W0 wheel projection.
#   raw | w0 | w0k1 / w0k2 / w0k3 = W0 + calf target <= -0.94 / -0.98 / -1.02 rad | k2 = raw + K2 only (interaction control)
# Evals: 100 m dash (6 seeds), stop_eval (dash empty / 10 kg / turn x derating off / on), physics-step wheel speed,
# requested torque per joint at cmd 5 / 6 / 7, heat table (thermal_table.py). Fresh output dirs. -> speed/y4_step1b.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/y4_step1b.txt; T=y4b
B=$C/pkg_ys3_c70
: > $OUT
mk() {  # mk <label> <mode> <calf qmax>
  P=$C/pkg_y4_$1; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt 0.10 measured $2 0 $3 > /dev/null
  [ -f $P/model_jit.pt ] || { echo "BUILD FAILED $1" >> $OUT; exit 1; }
}
mk w0k1 wheels -0.94
mk w0k2 wheels -0.98
mk w0k3 wheels -1.02
mk k2 none -0.98
L="w0k1 w0k2 w0k3 k2"
A="raw=$B/model_jit.pt w0=$C/pkg_y4_w0/model_jit.pt"; for v in $L; do A="$A $v=$C/pkg_y4_$v/model_jit.pt"; done
rm -rf speed/${T}_s0 speed/${T}_stops
echo "=== $(date +%H:%M) 100 m dash cap 7 (6 seeds; wheel columns are policy-rate samples)" >> $OUT
$PY tools/s0_eval.py speed/${T}_s0 $A >> $OUT 2>&1
echo "=== $(date +%H:%M) stop check (derating off / on)" >> $OUT
$PY tools/stop_eval.py speed/${T}_stops $A >> $OUT 2>&1
echo "=== physics-step wheel speed" >> $OUT
$PY tools/wheel_peak.py speed/${T}_stops raw w0 $L >> $OUT 2>&1
echo "=== heat-relevant torque (dash empty, derating off)" >> $OUT
$PY tools/thermal_table.py $(for v in raw w0 $L; do echo -n "$v=speed/${T}_stops/${v}_dash0_d0_s* "; done) >> $OUT 2>&1
echo "=== $(date +%H:%M) requested torque >= 95 % per joint, cmd 5 / 6 / 7" >> $OUT
for v in $L; do
  rm -rf speed/hs_measured/${T}_$v
  bash evalhs/run_hs.sh ${T}_$v $C/pkg_y4_$v/model_jit.pt 5.0 6.0 7.0 &
done
wait
$PY evalhs/over95_table.py speed/hs_measured $(for v in $L; do echo -n "${T}_$v "; done) 2>&1 \
  | grep -E "==|calf|thigh|wheel" >> $OUT
echo "Y4_STEP1B_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
