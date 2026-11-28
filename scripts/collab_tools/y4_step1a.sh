#!/usr/bin/env bash
# Y4 step 1a (Round 104 + Codex review 105): wheel screen on frozen YS3-620 at cap 7.0, no training.
#   raw | w40 fixed 40 rad/s target clip (fallback) | W0 90 % projection | W1 W0 + fade 39.0 | W2 W0 + fade 38.5 | W3 85 %
# Evals: 100 m dash (s0_eval, 6 seeds), stop_eval (dash empty / 10 kg / turn x derating off / on, 6 seeds),
# physics-step wheel speed (wheel_peak.py), requested torque per joint at cmd 5 / 6 / 7. Fresh output dirs.
# -> speed/y4_step1a.txt. Step 1b (calf caps on the chosen W) is a separate script after we pick W.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/y4_step1a.txt; T=y4a
B=$C/pkg_ys3_c70
: > $OUT
mk() {  # mk <label> <margin> <mode> <fade f0>
  P=$C/pkg_y4_$1; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt $2 measured $3 $4 0 > /dev/null
  [ -f $P/model_jit.pt ] || { echo "BUILD FAILED $1" >> $OUT; exit 1; }
}
mk w0 0.10 wheels 0
mk w1 0.10 wheels 39.0
mk w2 0.10 wheels 38.5
mk w3 0.15 wheels 0
L="w0 w1 w2 w3"
A="raw=$B/model_jit.pt w40=$C/pkg_ys3c70_w40/model_jit.pt"; for v in $L; do A="$A $v=$C/pkg_y4_$v/model_jit.pt"; done
rm -rf speed/${T}_s0 speed/${T}_stops
echo "=== $(date +%H:%M) 100 m dash cap 7 (6 seeds; wheel columns are policy-rate samples)" >> $OUT
$PY tools/s0_eval.py speed/${T}_s0 $A >> $OUT 2>&1
echo "=== $(date +%H:%M) stop check (derating off / on)" >> $OUT
$PY tools/stop_eval.py speed/${T}_stops $A >> $OUT 2>&1
echo "=== physics-step wheel speed" >> $OUT
$PY tools/wheel_peak.py speed/${T}_stops raw w40 $L >> $OUT 2>&1
echo "=== $(date +%H:%M) requested torque >= 95 % per joint, cmd 5 / 6 / 7" >> $OUT
for v in raw w40 $L; do
  case $v in raw) J=$B/model_jit.pt ;; w40) J=$C/pkg_ys3c70_w40/model_jit.pt ;; *) J=$C/pkg_y4_$v/model_jit.pt ;; esac
  rm -rf speed/hs_measured/${T}_$v
  bash evalhs/run_hs.sh ${T}_$v $J 5.0 6.0 7.0 &
  [ $(jobs -r | wc -l) -ge 6 ] && wait -n
done
wait
$PY evalhs/over95_table.py speed/hs_measured $(for v in raw w40 $L; do echo -n "${T}_$v "; done) 2>&1 \
  | grep -E "==|calf|thigh|wheel" >> $OUT
N=$(grep -c "dash0  off" $OUT); echo "rows check: stop_eval dash0-off rows $N (expect 6)" >> $OUT
echo "Y4_STEP1A_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
