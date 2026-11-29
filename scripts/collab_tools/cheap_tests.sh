#!/usr/bin/env bash
# ChatGPT Round 103 cheap tests (26 Nov, the team lead "Yes, start both"), CPU only. -> speed/cheap_tests.txt
#  (1) Wheel no-load sensitivity: EVAL-ONLY package copies whose deploy.yaml wheel velocity_limit (DC no-load speed) is
#      42 / 48 / 50 instead of 45 (stall 14 N m and the +-45 rad/s wheel target clip unchanged). Policies: clone @718,
#      wheel-projected TQWA @750, push-distilled RTPD @960. 100 m dash cap 7 (6 seeds) + requested-torque table at 7.0.
#      These are sensitivity scenarios for xTerra's unmeasured wheel curve, NOT deliverable packages.
#  (2) Command sweep for RTPD @960: fixed 6.0 / 6.5 / 7.0 / 7.25 / 7.5 (a21_eval, 2 seeds) + requested torque at 7.25 / 7.5.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/cheap_tests.txt
A=""
for P in r3d0b_718 tqwa_750 rtpd_960; do
  for V in 42 48 50; do
    D=$C/pkg_${P}_wnl$V; mkdir -p $D; rm -rf $D/params; cp -r $C/pkg_${P}_c70/params $D/; cp $C/pkg_${P}_c70/model_jit.pt $D/
    sed -i "/velocity_limit:/,/observations:/ s/- 45.0/- $V.0/" $D/params/deploy.yaml
    A="$A ${P}_w$V=$D/model_jit.pt"
  done
  A="$A ${P}_w45=$C/pkg_${P}_c70/model_jit.pt"
done
echo "=== (1) wheel no-load sensitivity, 100 m dash cap 7 (labels _wNN = wheel no-load NN rad/s)" > $OUT
grep -A4 "velocity_limit:" $C/pkg_rtpd_960_wnl50/params/deploy.yaml | tail -1 >> $OUT
$PY tools/s0_eval.py speed/wnl $A >> $OUT 2>&1
echo "=== requested torque >= 95 % at 7.0" >> $OUT
for P in r3d0b_718 tqwa_750 rtpd_960; do
  for V in 42 48 50; do bash evalhs/run_hs.sh ${P}_w$V $C/pkg_${P}_wnl$V/model_jit.pt 7.0 & done
  wait
done
for P in r3d0b_718 tqwa_750 rtpd_960; do
  $PY evalhs/over95_table.py speed/hs_measured ${P}_w42 ${P}_w48 ${P}_w50 2>&1 | grep -E "==|calf|thigh|wheel" >> $OUT
done
echo "=== (2) command sweep RTPD @960 (fixed commands, 2 seeds)" >> $OUT
XT_A21_FIX=6.0,6.5,7.0,7.25,7.5 $PY tools/a21_eval.py speed/cmd_rtpd rtpd960=$C/pkg_rtpd_960_c70/model_jit.pt > /dev/null 2>&1
$PY tools/r3_fix_table.py speed/cmd_rtpd/summary_rtpd960.json rtpd960 >> $OUT 2>&1
bash evalhs/run_hs.sh rtpd960_cmd $C/pkg_rtpd_960_c70/model_jit.pt 7.25 7.5
$PY evalhs/over95_table.py speed/hs_measured rtpd960_cmd 2>&1 | grep -E "==|calf|thigh|wheel" >> $OUT
echo CHEAP_DONE >> $OUT
