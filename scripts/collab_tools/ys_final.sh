#!/usr/bin/env bash
# W4-Y final gate (26 Nov) for one distilled checkpoint vs W3B-587, all at declared cap 6.0 (W3B's params):
# wheel-gap rule (stance_gate), posture + launch (p1_sweep, launch_eval), tracking sweep, turn-in-place gate (4 seeds),
# transitions / robustness, top view, and the measured 114-case battery x 3 noise seeds + self-contact pairs.
# Usage: ys_final.sh <label> <jit>  -> speed/ys_final_<label>.txt
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; cd $H
L=$1; J=$2; W=$H/ckpt/pkg_w3b_587_c60/model_587_jit.pt; LOG=$S/ys_final_$L.txt; : > $LOG
{ echo "=== $(date +%H:%M) wheel gap ($L, then w3b)"
  bash tools/stance_gate.sh ${L}_c60 $J | grep "^stance"
  bash tools/stance_gate.sh w3b_587_c60 $W | grep "^stance"
  echo "=== $(date +%H:%M) posture"
  $PY tools/p1_sweep.py $S/p1 w3b=$W $L=$J
  echo "=== $(date +%H:%M) launch / dash"
  $PY tools/launch_eval.py $S/launch_teach w3b=$W $L=$J
  echo "=== $(date +%H:%M) tracking"
  $PY tools/speed_sweep.py $S/s0_sweep $L=$J
  echo "=== $(date +%H:%M) turn in place (seeds 0-1)"
  PYTHONPATH=$H $PY tools/yaw_gate.py $S/y_gate $L=$J
  echo "=== $(date +%H:%M) transitions"
  $PY tools/yaw_trans.py $S/yaw_trans $L=$J w3b=$W 2>&1 | grep -v failed
  PYTHONPATH=$H $PY tools/yaw_topview.py $S/y_top $S/y_top_$L.png 1.0 $L=$J w3b=$W
  for ns in 0 1 2; do
    echo "=== $(date +%H:%M) battery seed $ns"
    XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh ${L}_c60_n$ns $J 10
    $PY tools/sweep93.py speed/deva_sweep ${L}_c60_n${ns}_measured
    $PY tools/selfcol_pairs.py speed/deva_sweep/${L}_c60_n${ns}_measured | tail -1
  done; } >> $LOG 2>&1
echo YS_FINAL_DONE >> $LOG
