#!/usr/bin/env bash
# Full deliverable gate (26 Nov, the team lead "Yes, run the gates"): same steps as ys_final.sh, reference = YS3-620 instead of
# W3B, label used as given (it carries the cap). Usage: gate_final.sh <label> <jit>  -> speed/gate_final_<label>.txt
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; cd $H
L=$1; J=$2; R=$H/ckpt/pkg_ys3_620_c60/model_620_jit.pt; LOG=$S/gate_final_$L.txt; : > $LOG
{ echo "=== $(date +%H:%M) wheel gap ($L)"
  bash tools/stance_gate.sh $L $J | grep "^stance"
  echo "=== $(date +%H:%M) posture"
  $PY tools/p1_sweep.py $S/p1 ys3_620=$R $L=$J
  echo "=== $(date +%H:%M) launch / dash"
  $PY tools/launch_eval.py $S/launch_teach ys3_620=$R $L=$J
  echo "=== $(date +%H:%M) tracking"
  $PY tools/speed_sweep.py $S/s0_sweep $L=$J
  echo "=== $(date +%H:%M) turn in place (seeds 0-1)"
  PYTHONPATH=$H $PY tools/yaw_gate.py $S/y_gate $L=$J
  echo "=== $(date +%H:%M) transitions"
  $PY tools/yaw_trans.py $S/yaw_trans $L=$J 2>&1 | grep -v failed
  for ns in ${NS:-0 1 2}; do
    echo "=== $(date +%H:%M) battery seed $ns"
    XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh ${L}_n$ns $J 10
    $PY tools/sweep93.py speed/deva_sweep ${L}_n${ns}_measured
    $PY tools/selfcol_pairs.py speed/deva_sweep/${L}_n${ns}_measured | tail -1
  done; } >> $LOG 2>&1
echo GATE_DONE >> $LOG
