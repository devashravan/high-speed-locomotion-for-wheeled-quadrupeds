#!/usr/bin/env bash
# Wheel-target cap test (26 Nov): TQS4 @850 with wheel targets clipped to +-42 and +-40 rad/s (wrapper, no training):
# 100 m dash cap 7 (6 seeds) + gait audit + requested-torque / long-run table in the team lead's eval (measured legs).
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/wclip.txt
B=$C/pkg_tqs4_850_c70
for V in 42 40; do
  P=$C/pkg_tqs4_850_w$V; mkdir -p $P; rm -rf $P/params; cp -r $B/params $P/
  $PY tools/wheel_gov.py $B/model_jit.pt $P/model_jit.pt clip $V > /dev/null
done
echo "=== 100 m dash cap 7 (raw tqs4_850: 6.38 / 17.18)" > $OUT
$PY tools/s0_eval.py speed/wclip w42=$C/pkg_tqs4_850_w42/model_jit.pt w40=$C/pkg_tqs4_850_w40/model_jit.pt >> $OUT 2>&1
PYTHONPATH=$PWD $PY tools/gait_audit.py speed/wclip w42 w40 >> $OUT 2>&1
bash evalhs/run_hs.sh tqs4_850_w42 $C/pkg_tqs4_850_w42/model_jit.pt 6.0 7.0 &
bash evalhs/run_hs.sh tqs4_850_w40 $C/pkg_tqs4_850_w40/model_jit.pt 6.0 7.0 &
wait
$PY evalhs/over95_table.py speed/hs_measured tqs4_850_w42 tqs4_850_w40 >> $OUT 2>&1
echo WCLIP_DONE >> $OUT
