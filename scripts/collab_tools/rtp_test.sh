#!/usr/bin/env bash
# Rear-thigh push test (26 Nov, the team lead "Yes, test the push"): H1 @925 (6.06 m/s, compliant line) wrapped with rtp.py,
# push 0 (clamp only, control) / 2 / 4 / 6 / 8 N m while the rear thigh retracts in a straight sprint. No training.
# -> speed/rtp.txt: 100 m dash cap 7 (6 seeds) + gait audit; joint power audit at 7.0; requested-torque table at 7.0.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/rtp.txt
B=$C/pkg_tqh1_925_c70
A=""
for T in 0 2 4 6 8; do
  P=$C/pkg_rtp$T; mkdir -p $P; rm -rf $P/params; cp -r $B/params $P/
  $PY tools/rtp.py $B/model_jit.pt $P/model_jit.pt $T > /dev/null
  A="$A rtp$T=$P/model_jit.pt"
done
echo "=== 100 m dash cap 7 (H1 @925 raw ~6.06)" > $OUT
$PY tools/s0_eval.py speed/rtp base=$B/model_jit.pt $A >> $OUT 2>&1
PYTHONPATH=$PWD $PY tools/gait_audit.py speed/rtp base rtp0 rtp2 rtp4 rtp6 rtp8 >> $OUT 2>&1
echo "=== joint power audit at 7.0 (thighs / calves)" >> $OUT
$PY tools/joint_audit.py speed/rtp_ja 7.0 base=$B/model_jit.pt rtp4=$C/pkg_rtp4/model_jit.pt rtp8=$C/pkg_rtp8/model_jit.pt \
  2>&1 | grep -E "==|joint|thigh|calf" >> $OUT
echo "=== requested torque >= 95 % at 7.0" >> $OUT
for T in 4 8; do bash evalhs/run_hs.sh rtp$T $C/pkg_rtp$T/model_jit.pt 7.0 & done
wait
$PY evalhs/over95_table.py speed/hs_measured rtp4 rtp8 >> $OUT 2>&1
echo RTP_DONE >> $OUT
