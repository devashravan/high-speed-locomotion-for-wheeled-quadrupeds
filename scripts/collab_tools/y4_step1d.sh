#!/usr/bin/env bash
# Objective A step 1d (27 Nov, no training): soft knee guard + cheap peak-speed probes on frozen YS3-620 (cap 7).
#   wg1 / wg2 / wg3 / wg4 = W0 + knee guard (m0, m1, Tp) = (0.05,0.10,0.02) / (0.06,0.16,0.02) / (0.08,0.25,0.02) / (0.03,0.08,0.02)
#   rg2 / rg4            = raw wheels + guard (0.06,0.16,0.02) / (0.03,0.08,0.02)
#   rtp4 / rtp6          = raw + scripted rear-thigh push 4 / 6 N m (rtp.py), dash only
#   rawc80               = raw with the declared cap at 8.0 (eval-only deploy copy), dash only
# Evals: 100 m dash (6 seeds: peak, held); stop_eval on dash / 10 kg / 3 pushes / uneven 8 cm with derating off and
# STRONG derating (band 0.05 rad, kp x 0.1). -> speed/y4_step1d.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/y4_step1d.txt; T=y4d
B=$C/pkg_ys3_c70
: > $OUT
mk() {  # mk <label> <mode> <guard spec>
  P=$C/pkg_y4_$1; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt 0.10 measured $2 0 0 $3 > /dev/null
  [ -f $P/model_jit.pt ] || { echo "BUILD FAILED $1" >> $OUT; exit 1; }
}
mk wg1 wheels 0.05,0.10,0.02
mk wg2 wheels 0.06,0.16,0.02
mk wg3 wheels 0.08,0.25,0.02
mk wg4 wheels 0.03,0.08,0.02
mk rg2 none 0.06,0.16,0.02
mk rg4 none 0.03,0.08,0.02
for d in 4 6; do
  P=$C/pkg_y4_rtp$d; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/rtp.py $B/model_jit.pt $P/model_jit.pt $d > /dev/null
done
P=$C/pkg_y4_rawc80; mkdir -p $P; rm -rf $P/params; cp -r $B/params $P/; cp $B/model_jit.pt $P/
sed -i "/lin_vel_x:/,/lin_vel_y:/ s/- 7.0/- 8.0/" $P/params/deploy.yaml
G="wg1 wg2 wg3 wg4 rg2 rg4"
A=""; for v in $G rtp4 rtp6 rawc80; do A="$A $v=$C/pkg_y4_$v/model_jit.pt"; done
rm -rf speed/${T}_s0 speed/${T}_stops
echo "=== $(date +%H:%M) 100 m dash (6 seeds). Reference: raw 5.99 held / 6.08 peak, w0 5.88 / 5.96, w0c87 5.27 / 5.40" >> $OUT
$PY tools/s0_eval.py speed/${T}_s0 $A 2>/dev/null >> $OUT
A=""; for v in $G; do A="$A $v=$C/pkg_y4_$v/model_jit.pt"; done
echo "=== $(date +%H:%M) stop check: derating off / STRONG (0.05 rad, kp x 0.1)" >> $OUT
XT_CASES=dash0,dash10,push3,uneven8 XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=24 \
  $PY tools/stop_eval.py speed/${T}_stops $A 2>/dev/null | cut -c1-240 >> $OUT
echo "=== heat-relevant torque (dash, derating off)" >> $OUT
$PY tools/thermal_table.py $(for v in $G; do echo -n "$v=speed/${T}_stops/${v}_dash0_d0_s* "; done) 2>&1 | grep -E "label|thigh|calf" >> $OUT
echo "Y4_STEP1D_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
