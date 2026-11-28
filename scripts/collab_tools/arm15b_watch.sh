#!/usr/bin/env bash
# Mars: arm 15 gates (ChatGPT round 5 + 5b corrections). Labels 75..199 (= its updates 25..150 after resuming from arm 12 @50).
# Every label: team eval group D (23 runs, measured law) + the sprint / launch / payload gate on seeds 0-9 (arm8_gate
# --payload-adaptive: loads at the 6.0 request, the robot chooses its speed) + cohort levels from TensorBoard.
# Every 50 updates (labels 100, 150, 199): the full 93-case eval as well. Log: ~/claude_stab/speed/arm15b_gate.txt (mirrored).
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm15b_gate.txt; touch $LOG
cd $H
for N in 225 250 275 298; do
  while true; do
    R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm15b 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm15b exit" $H/arm15b.log 2>/dev/null; then echo "A15B_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    sleep 20
  done
  sleep 5
  L=arm15b_$N; P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/
  { echo "=== $(date +%H:%M) arm15b label $N"
    $PY tools/tb_raw.py $R "Curriculum/a15_levels/launch_level,Curriculum/a15_levels/launch_success,Curriculum/a15_levels/uneven_level,Curriculum/a15_levels/uneven_success,Episode_Termination/fell_over" $N 2>&1 | tail -2
    LAW=measured bash tools/deva_sweep.sh ${L}D $P/model_${N}_jit.pt 4 D
    $PY tools/sweep93.py speed/deva_sweep ${L}D_measured | head -1
    $PY scripts/arm8_gate.py $P/model_${N}_jit.pt $S/a15bg_$N --payload-adaptive --heading-hold line --jobs 4 --seeds 0 1 2 3 4 5 6 7 8 9
    $PY tools/launch_line.py $S/a15bg_$N/dash
    $PY tools/arm10_curves.py $R $N | tail -2
    case $N in 250|298)
      LAW=measured bash tools/deva_sweep.sh $L $P/model_${N}_jit.pt 4
      $PY tools/sweep93.py speed/deva_sweep ${L}_measured | head -1;;
    esac; } >> $LOG 2>&1
done
echo A15B_DONE >> $LOG
