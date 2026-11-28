#!/usr/bin/env bash
# Mars: arm 16 gates (ChatGPT round 9). Resumed from 15b @250, checkpoints every 5 updates (255 ... 345, final 349).
# Every checkpoint: forward-high 10 kg launch at 5.0 and 6.0 (launch_bisect.sh: fell / distance / peak pitch, first 3 s) and the
#   TensorBoard launch stats (success and peak pitch per command).
# Labels 275 / 325: groups D + E, self-collision margins, payload gate with line hold, launch line, entry speed.
# Labels 300 / 349: the same with the full 93 cases. Log: ~/claude_stab/speed/arm16_gate.txt (mirrored).
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm16_gate.txt; touch $LOG
cd $H
TAGS="Curriculum/a16_launch_stats/success_5,Curriculum/a16_launch_stats/success_6,Curriculum/a16_launch_stats/peak3_deg_5,Curriculum/a16_launch_stats/peak3_deg_6,Curriculum/a16_launch_stats/peak10_deg_6,Curriculum/a15_levels/uneven_level,Episode_Reward/a16_launch_posture,Episode_Termination/fell_over"
run_dir() { ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm16 2>/dev/null | tail -1; }
for N in $(seq 255 5 345) 349; do
  while true; do
    R=$(run_dir)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm16 exit" $H/arm16.log 2>/dev/null && [ ! -f "$R/model_${N}_jit.pt" ]; then echo "A16_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    sleep 15
  done
  sleep 3
  { echo "=== $(date +%H:%M) arm16 checkpoint $N"
    $PY tools/tb_raw.py $R "$TAGS" $N 2>&1 | tail -2
    bash tools/launch_bisect.sh a16_$N "a16_$N:$R/model_${N}_jit.pt" | grep "^bisect"; } >> $LOG 2>&1
  case $N in 275|300|325|349) ;; *) continue;; esac
  L=arm16_$N; P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/
  { echo "=== $(date +%H:%M) arm16 label $N"
    case $N in
      300|349) LAW=measured bash tools/deva_sweep.sh $L $P/model_${N}_jit.pt 4
               $PY tools/sweep93.py speed/deva_sweep ${L}_measured | head -2
               $PY tools/selfcol_pairs.py speed/deva_sweep/${L}_measured | tail -1;;
      *)       LAW=measured bash tools/deva_sweep.sh ${L}DE $P/model_${N}_jit.pt 4 D,E
               $PY tools/sweep93.py speed/deva_sweep ${L}DE_measured | head -2
               $PY tools/selfcol_pairs.py speed/deva_sweep/${L}DE_measured | tail -1;;
    esac
    $PY scripts/arm8_gate.py $P/model_${N}_jit.pt $S/a16g_$N --payload-adaptive --heading-hold line --jobs 4 --seeds 0 1 2 3 4 5 6 7 8 9
    $PY tools/launch_line.py $S/a16g_$N/dash
    $PY tools/entry_speed.py $S/a16g_$N; } >> $LOG 2>&1
done
echo A16_DONE >> $LOG
