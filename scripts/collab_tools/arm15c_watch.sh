#!/usr/bin/env bash
# Mars: arm 15c gates (ChatGPT round 8). Resumed from arm 15b @298: labels 325 350 375 397 (its updates ~25/50/75/100).
# Every label: cohort levels (incl. top-command success) from TensorBoard, team eval group D (23 runs, measured law), the
# sprint / launch / payload gate on seeds 0-9 with the eval's line hold (arm8_gate --payload-adaptive --heading-hold line),
# launch line, speed entering the rough (entry_speed.py). Labels 350 and 397: the full 93-case eval as well.
# Waits for the arm 15b watcher to finish first (Mars evaluator cap ~6). Log: ~/claude_stab/speed/arm15c_gate.txt (mirrored).
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm15c_gate.txt; touch $LOG
cd $H
while ! grep -q "A15B_DONE" $S/arm15b_gate.txt 2>/dev/null; do sleep 30; done
for N in 325 350 375 397; do
  while true; do
    R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm15c 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm15c exit" $H/arm15c.log 2>/dev/null; then echo "A15C_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    sleep 20
  done
  sleep 5
  L=arm15c_$N; P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/
  { echo "=== $(date +%H:%M) arm15c label $N"
    $PY tools/tb_raw.py $R "Curriculum/a15_levels/launch_level,Curriculum/a15_levels/uneven_level,Curriculum/a15_levels/uneven_success,Curriculum/a15_levels/uneven_top_success,Episode_Termination/a15_lane_exit,Episode_Termination/fell_over" $N 2>&1 | tail -2
    LAW=measured bash tools/deva_sweep.sh ${L}D $P/model_${N}_jit.pt 4 D
    $PY tools/sweep93.py speed/deva_sweep ${L}D_measured | head -1
    $PY scripts/arm8_gate.py $P/model_${N}_jit.pt $S/a15cg_$N --payload-adaptive --heading-hold line --jobs 4 --seeds 0 1 2 3 4 5 6 7 8 9
    $PY tools/launch_line.py $S/a15cg_$N/dash
    $PY tools/entry_speed.py $S/a15cg_$N
    $PY tools/arm10_curves.py $R $N | tail -2
    case $N in 350|397)
      LAW=measured bash tools/deva_sweep.sh $L $P/model_${N}_jit.pt 4
      $PY tools/sweep93.py speed/deva_sweep ${L}_measured | head -1;;
    esac; } >> $LOG 2>&1
done
echo A15C_DONE >> $LOG
