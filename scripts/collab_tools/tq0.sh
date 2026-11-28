#!/usr/bin/env bash
# TQ0 (ChatGPT Round 101), measured legs: frozen YS3 and the clone with the motor envelope scaled to 95 % / 90 % (actuator
# only, actions unmodified) vs the 95 % governor; 100 m dash cap 7, 6 seeds. Plus the REQUESTED-torque compliance metric
# (raw PD request per physics substep) for YS3 raw / governed.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/tq0.txt
rm -rf evalhs/scripts; tar xzf evalhs.tgz -C evalhs
Y=$C/pkg_ys3_c70/model_jit.pt; K=$C/pkg_r3d0b_718_c70/model_jit.pt
echo "=== TQ0: 100 m dash cap 7, motor envelope x1 / x0.95 / x0.90 (actions unmodified)" > $OUT
$PY tools/s0_eval.py speed/tq0 "ys3%0.95=$Y" "ys3%0.90=$Y" "clone%0.95=$K" "clone%0.90=$K" >> $OUT 2>&1
echo "(x1 rows: ys3 5.99 / 17.88, clone 6.65 / 16.40; governed 95 %: ys3 5.75 / 18.63, clone 5.23 / 20.41)" >> $OUT
echo "=== requested torque (per substep), measured legs" >> $OUT
bash evalhs/run_hs.sh ys3_req $Y 5.0 6.0 7.0 &
bash evalhs/run_hs.sh ys3_gm_req $C/pkg_ys3_gm/model_jit.pt 5.0 6.0 7.0 &
wait
$PY evalhs/over95_table.py speed/hs_measured ys3_req ys3_gm_req >> $OUT 2>&1
echo TQ0_DONE >> $OUT
