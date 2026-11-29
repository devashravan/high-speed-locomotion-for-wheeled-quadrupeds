#!/usr/bin/env bash
# 95 % torque rule on the judge's MEASURED leg curve (26 Nov, the team lead "Yes, use measured"); wheels on the deploy.yaml line.
#  (1) the team lead's eval (measured legs) raw: YS3-620, clone @718, Robust3 x0.85, teammate C model_200 -> over95 table
#  (2) governor with measured legs: 100 m dash cap 7 (6 seeds, judge evaluator) + gait audit, and the over95 table
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/gov95m.txt
rm -rf evalhs/scripts; tar xzf evalhs.tgz -C evalhs
H=speed/hs_measured
echo "=== (1) raw, measured legs: share of ticks >= 95 % of limit" > $OUT
bash evalhs/run_hs.sh ys3 $C/pkg_ys3_620_c60/model_620_jit.pt 5.0 6.0 &
bash evalhs/run_hs.sh clone718 $C/pkg_r3d0b_718_c70/model_jit.pt &
bash evalhs/run_hs.sh r2 $C/pkg_r3m_r2_c70/model_jit.pt &
bash evalhs/run_hs.sh umang200 $C/pkg_umang200/model_200.pt 5.0 5.9 6.5 &
wait
$PY evalhs/over95_table.py $H ys3 clone718 r2 umang200 >> $OUT 2>&1
mk() { P=$C/pkg_$1; mkdir -p $P; rm -rf $P/params; cp -r $3 $P/; cp $2 $P/model_jit.pt; }
mk ys3_gm $C/pkg_ys3_620_c60/model_620_jit.pt $C/pkg_w3b_587_c70/params
mk clone718_gm $C/pkg_r3d0b_718_c70/model_jit.pt $C/pkg_w3b_587_c70/params
mk r2_gm $C/pkg_r3m_r2_c70/model_jit.pt $C/pkg_r3m_r2_c70/params
for L in ys3_gm clone718_gm r2_gm; do $PY tools/gov95.py $C/pkg_$L/model_jit.pt $C/pkg_$L/model_jit.pt 0.05 measured > /dev/null; done
echo "=== (2) 100 m dash cap 7, governed on the measured curve (raw rows: ys3 5.99/17.88, clone 6.65/16.40, r2 6.73/16.18)" >> $OUT
$PY tools/s0_eval.py speed/gov95m ys3gm=$C/pkg_ys3_gm/model_jit.pt clonegm=$C/pkg_clone718_gm/model_jit.pt \
  r2gm=$C/pkg_r2_gm/model_jit.pt umang=$C/pkg_umang200/model_200.pt >> $OUT 2>&1
PYTHONPATH=$PWD $PY tools/gait_audit.py speed/gov95m ys3gm clonegm r2gm umang >> $OUT 2>&1
echo "=== (2b) governed, measured legs: share of ticks >= 95 % of limit" >> $OUT
bash evalhs/run_hs.sh ys3_gm $C/pkg_ys3_gm/model_jit.pt 5.0 6.0 6.5 7.0 &
bash evalhs/run_hs.sh clone718_gm $C/pkg_clone718_gm/model_jit.pt &
bash evalhs/run_hs.sh r2_gm $C/pkg_r2_gm/model_jit.pt &
wait
$PY evalhs/over95_table.py $H ys3_gm clone718_gm r2_gm >> $OUT 2>&1
echo GOV95M_DONE >> $OUT
