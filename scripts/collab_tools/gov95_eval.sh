#!/usr/bin/env bash
# 95 % torque-rule cost measurement (26 Nov, the team lead: torque <= 95 % of the torque-speed limit at every omega, wheels too).
# Wrap YS3-620, the R3D0b clone @718 and Robust3 x0.85 with gov95.py, then: 100 m dash at cap 7 (6 seeds, s0_eval,
# teammate A's judge evaluator) + FK gait audit, raw vs governed; the team lead's eval_policy_dhav1w.py forward sweep on the governed
# ones (over95 table). -> speed/gov95.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/gov95.txt
mk() {  # mk <label> <src_jit> <params_dir>
  P=$C/pkg_$1; mkdir -p $P; rm -rf $P/params; cp -r $3 $P/; cp $2 $P/model_jit.pt
}
mk ys3_c70 $C/pkg_ys3_620_c60/model_620_jit.pt $C/pkg_w3b_587_c70/params
mk ys3_g95 $C/pkg_ys3_620_c60/model_620_jit.pt $C/pkg_w3b_587_c70/params
mk clone718_g95 $C/pkg_r3d0b_718_c70/model_jit.pt $C/pkg_w3b_587_c70/params
mk r2_g95 $C/pkg_r3m_r2_c70/model_jit.pt $C/pkg_r3m_r2_c70/params
for L in ys3_g95 clone718_g95 r2_g95; do
  $PY tools/gov95.py $C/pkg_$L/model_jit.pt $C/pkg_$L/model_jit.pt 0.05 > /dev/null
done
echo "=== 100 m dash cap 7, raw vs 95 % governed" > $OUT
$PY tools/s0_eval.py speed/gov95 ys3=$C/pkg_ys3_c70/model_jit.pt ys3g=$C/pkg_ys3_g95/model_jit.pt \
  clone=$C/pkg_r3d0b_718_c70/model_jit.pt cloneg=$C/pkg_clone718_g95/model_jit.pt \
  r2=$C/pkg_r3m_r2_c70/model_jit.pt r2g=$C/pkg_r2_g95/model_jit.pt >> $OUT 2>&1
PYTHONPATH=$PWD $PY tools/gait_audit.py speed/gov95 ys3 ys3g clone cloneg r2 r2g >> $OUT 2>&1
echo "=== the team lead eval, governed: share of ticks >= 95 % of limit" >> $OUT
bash evalhs/run_hs.sh ys3_g95 $C/pkg_ys3_g95/model_jit.pt 5.0 6.0 6.5 7.0 &
bash evalhs/run_hs.sh clone718_g95 $C/pkg_clone718_g95/model_jit.pt &
bash evalhs/run_hs.sh r2_g95 $C/pkg_r2_g95/model_jit.pt &
wait
$PY evalhs/over95_table.py speed/hs ys3_g95 clone718_g95 r2_g95 >> $OUT 2>&1
for L in ys3_g95 clone718_g95 r2_g95; do echo "--- $L runs"; cut -d, -f1-12 speed/hs/$L/summary.csv | head -8; done >> $OUT
echo GOV95_DONE >> $OUT
