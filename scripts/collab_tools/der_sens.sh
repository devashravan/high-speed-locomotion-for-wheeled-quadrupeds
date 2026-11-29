#!/usr/bin/env bash
# Derating sensitivity (27 Nov, the team lead: "is the knee fix even worth it?"). No training.
# Policies at cap 7: raw YS3-620, w0 (wheel fix only), w0c87 (wheel fix + mildest calf cap).
# Cases: dash empty / 10 kg, uneven 8 cm, bars 10 cm, mixed course, 3 alternating 250 N pushes at max speed; 6 seeds.
# Settings: no derating; band 0.05 rad with kp x 0.3 (our proxy), x 0.1, x 0.0; band 0.10 rad with kp x 0.1.
# -> speed/der_sens.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/der_sens.txt
A="raw=$C/pkg_ys3_c70/model_jit.pt w0=$C/pkg_y4_w0/model_jit.pt w0c87=$C/pkg_y4_w0c87/model_jit.pt"
export XT_CASES=dash0,dash10,uneven8,bars10,mixed,push3 XT_JOBS=24
: > $OUT
run() {  # run <tag> <band> <kp> <ders>
  echo "=== $(date +%H:%M) $1" >> $OUT
  XT_DER_M=$2 XT_DER_KP=$3 XT_DERS=$4 $PY tools/stop_eval.py speed/ds_$1 $A 2>/dev/null | cut -c1-150 >> $OUT
}
run m05_k03 0.05 0.3 0,1
run m05_k01 0.05 0.1 1
run m05_k00 0.05 0.0 1
run m10_k01 0.10 0.1 1
echo "DER_SENS_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
