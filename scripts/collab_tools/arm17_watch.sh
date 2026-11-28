#!/usr/bin/env bash
# Mars: arm 17 gates (ChatGPT round 11b). Resumed from 15b @250, checkpoints every 5 updates (255 ... 345, final 349).
# Every 10 updates + 275 / 325 / 349: training stand stats from TensorBoard and the evaluator stand-then-launch test
#   (launch_settle.sh: settle 0.02 / 1 / 3 s x commands 5 / 6, forward-high 10 kg).
# 275 / 325: groups D + E with self-collision margins, the payload gate with line hold, launch line, entry speed.
# 300 / 349: the full 93 cases with self-collision margins, the payload gate, launch line, entry speed.
# Log: ~/claude_stab/speed/arm17_gate.txt (mirrored).
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm17_gate.txt; touch $LOG
cd $H
TAGS="Curriculum/a17_stand_stats/launch_stand_abs_vx,Curriculum/a17_stand_stats/launch_stand_abs_pitch_max_deg,Curriculum/a17_stand_stats/launch_stand_disp_m,Curriculum/a17_stand_stats/launch5_launch_peak_deg,Curriculum/a17_stand_stats/launch6_launch_peak_deg,Episode_Termination/fell_over"
run_dir() { ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm17 2>/dev/null | tail -1; }
for N in 260 270 275 280 290 300 310 320 325 330 340 349; do
  while true; do
    R=$(run_dir)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm17 exit" $H/arm17.log 2>/dev/null && [ ! -f "$R/model_${N}_jit.pt" ]; then echo "A17_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    sleep 15
  done
  sleep 3
  L=arm17_$N; P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/
  { echo "=== $(date +%H:%M) arm17 label $N"
    $PY tools/tb_raw.py $R "$TAGS" $N 2>&1 | tail -2
    bash tools/launch_settle.sh a17_$N $P/model_${N}_jit.pt
    case $N in
      275|325) LAW=measured bash tools/deva_sweep.sh ${L}DE $P/model_${N}_jit.pt 4 D,E
               $PY tools/sweep93.py speed/deva_sweep ${L}DE_measured | head -2
               $PY tools/selfcol_pairs.py speed/deva_sweep/${L}DE_measured | grep -E "SELF|min clear";;
      300|349) LAW=measured bash tools/deva_sweep.sh $L $P/model_${N}_jit.pt 4
               $PY tools/sweep93.py speed/deva_sweep ${L}_measured | head -2
               $PY tools/selfcol_pairs.py speed/deva_sweep/${L}_measured | grep -E "SELF|min clear";;
    esac
    case $N in 275|300|325|349)
      $PY scripts/arm8_gate.py $P/model_${N}_jit.pt $S/a17g_$N --payload-adaptive --heading-hold line --jobs 4 --seeds 0 1 2 3 4 5 6 7 8 9
      $PY tools/launch_line.py $S/a17g_$N/dash
      $PY tools/entry_speed.py $S/a17g_$N;;
    esac; } >> $LOG 2>&1
done
echo A17_DONE >> $LOG
