#!/usr/bin/env bash
# Objective A step 1e (27 Nov, no training): knee SWING BRAKE on frozen YS3-620 (cap 7). The rear knees reach the straight
# stop only in swing (wheel inertia) while the motor pulls back ~15 N m; the guard now demands a flexion torque B near the
# stop: spec m0,m1,m2,tp,B (full brake inside m0, ramp m0..m1, extension torque fades m1..m2, prediction horizon tp).
#   rb1 = raw wheels + 0.05,0.15,0.30,0.02,40    rb2 = raw + 0.05,0.15,0.30,0.04,40
#   rb3 = raw + 0.05,0.20,0.40,0.04,60           rb4 = raw + 0.03,0.10,0.20,0.03,60
#   wb2 / wb3 = W0 wheels + the rb2 / rb3 guard
# Evals: 100 m dash (6 seeds); stop_eval on dash / 10 kg / 3 pushes / uneven 8 cm, derating off and STRONG (0.05 rad, x0.1);
# knee phase check on one logged dash per variant. -> speed/y4_step1e.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/y4_step1e.txt; T=y4e
B=$C/pkg_ys3_c70
: > $OUT
mk() {  # mk <label> <mode> <guard spec>
  P=$C/pkg_y4_$1; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt 0.10 measured $2 0 0 $3 > /dev/null
  [ -f $P/model_jit.pt ] || { echo "BUILD FAILED $1" >> $OUT; exit 1; }
}
mk rb1 none 0.05,0.15,0.30,0.02,40
mk rb2 none 0.05,0.15,0.30,0.04,40
mk rb3 none 0.05,0.20,0.40,0.04,60
mk rb4 none 0.03,0.10,0.20,0.03,60
mk wb2 wheels 0.05,0.15,0.30,0.04,40
mk wb3 wheels 0.05,0.20,0.40,0.04,60
G="rb1 rb2 rb3 rb4 wb2 wb3"
A=""; for v in $G; do A="$A $v=$C/pkg_y4_$v/model_jit.pt"; done
rm -rf speed/${T}_s0 speed/${T}_stops speed/${T}_ja
echo "=== $(date +%H:%M) 100 m dash (6 seeds). Reference: raw 5.99 held / 6.08 peak, w0 5.88 / 5.96" >> $OUT
$PY tools/s0_eval.py speed/${T}_s0 $A 2>/dev/null >> $OUT
echo "=== $(date +%H:%M) stop check: derating off / STRONG (0.05 rad, kp x 0.1)" >> $OUT
XT_CASES=dash0,dash10,push3,uneven8 XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=24 \
  $PY tools/stop_eval.py speed/${T}_stops $A 2>/dev/null | cut -c1-240 >> $OUT
echo "=== heat-relevant torque (dash, derating off)" >> $OUT
$PY tools/thermal_table.py $(for v in $G; do echo -n "$v=speed/${T}_stops/${v}_dash0_d0_s* "; done) 2>&1 | grep -E "label|thigh|calf" >> $OUT
echo "=== $(date +%H:%M) knee phase at cmd 6.0 (one seed each)" >> $OUT
XT_EVAL_WHEEL_LOG=1 $PY tools/joint_audit.py speed/${T}_ja 6.0 $A > /dev/null 2>&1
$PY tools/knee_phase.py "speed/${T}_ja/*_s0" 2>/dev/null >> $OUT
echo "Y4_STEP1E_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
