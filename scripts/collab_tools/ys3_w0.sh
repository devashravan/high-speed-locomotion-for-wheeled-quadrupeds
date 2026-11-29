#!/usr/bin/env bash
# YS3 wheel test (26 Nov, before ChatGPT Round 104): no training. YS3-620 at cap 7.0 raw vs the same wheel treatments
# the clone got in TQW0: w40 fixed 40 rad/s target cap, p95 / p90 state-dependent wheel torque projection (legs untouched).
# -> speed/ys3_w0.txt: 100 m dash cap 7 (6 seeds, peak / held), requested torque per joint at 5 / 6 / 7 (the team lead's eval),
# joint power audit at 6.0.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/ys3_w0.txt
B=$C/pkg_ys3_c70
mk() {  # mk <label> <mode>
  P=$C/pkg_$1; mkdir -p $P; rm -rf $P/params; cp -r $B/params $P/
  case $2 in
    w40) $PY tools/wheel_gov.py $B/model_jit.pt $P/model_jit.pt clip 40 > /dev/null ;;
    p95) $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt 0.05 measured wheels > /dev/null ;;
    p90) $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt 0.10 measured wheels > /dev/null ;;
  esac
}
for m in w40 p95 p90; do mk ys3c70_$m $m; done
echo "=== 100 m dash cap 7 (6 seeds)" > $OUT
$PY tools/s0_eval.py speed/ys3_w0 ys3c70=$B/model_jit.pt ys3c70_w40=$C/pkg_ys3c70_w40/model_jit.pt \
  ys3c70_p95=$C/pkg_ys3c70_p95/model_jit.pt ys3c70_p90=$C/pkg_ys3c70_p90/model_jit.pt >> $OUT 2>&1
echo "=== requested torque >= 95 % (measured legs), all joints" >> $OUT
for L in ys3c70 ys3c70_p95 ys3c70_p90; do
  case $L in ys3c70) J=$B/model_jit.pt ;; *) J=$C/pkg_$L/model_jit.pt ;; esac
  bash evalhs/run_hs.sh w0_$L $J 5.0 6.0 7.0 &
done
wait
$PY evalhs/over95_table.py speed/hs_measured w0_ys3c70 w0_ys3c70_p95 w0_ys3c70_p90 >> $OUT 2>&1
echo "=== joint power audit at 6.0" >> $OUT
XT_EVAL_WHEEL_LOG=1 $PY tools/joint_audit.py speed/ys3_w0_ja 6.0 ys3c70=$B/model_jit.pt \
  ys3c70_p90=$C/pkg_ys3c70_p90/model_jit.pt >> $OUT 2>&1
echo YS3_W0_DONE >> $OUT
cat $OUT
