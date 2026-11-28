#!/usr/bin/env bash
# Governed YS3 gate (26 Nov, ChatGPT Round 97 item 6): before clipping wheel targets at 40 rad/s everywhere in training,
# check YS3-620 + a 40 rad/s wheel-target governor on the measured 114-case battery (3 noise seeds), turn in place and
# the 10-seed obstacle group. -> speed/gov_battery.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
P=$C/pkg_ys3_620_g40_c60; mkdir -p $P; rm -rf $P/params; cp -r $C/pkg_ys3_620_c60/params $P/
$PY tools/wheel_gov.py $C/pkg_ys3_620_c60/model_620_jit.pt $P/model_jit.pt clip 40 > /dev/null
J=$P/model_jit.pt; LOG=speed/gov_battery.txt; : > $LOG
for ns in 0 1 2; do
  XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh ys3g40_c60_n$ns $J 10 >> /dev/null 2>&1
  $PY tools/sweep93.py speed/deva_sweep ys3g40_c60_n${ns}_measured >> $LOG 2>&1
  $PY tools/selfcol_pairs.py speed/deva_sweep/ys3g40_c60_n${ns}_measured | tail -1 >> $LOG 2>&1
done
PYTHONPATH=$PWD $PY tools/yaw_gate.py speed/y_gate ys3g40=$J >> $LOG 2>&1
echo GOV_DONE >> $LOG
