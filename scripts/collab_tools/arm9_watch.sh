#!/usr/bin/env bash
# Mars: GPT's arm-8 gate (scripts/arm8_gate.py: standing 100 m + 10 kg at (0,0,+14) / (+7,0,+14) cm on 10 cm uneven,
# seeds 0-4, measured law, no heading hold, 6 m/s, Stab2-250's params) on every saved label of run arm9, plus the
# lane and anchor curves from TensorBoard. At most 4 evaluator processes. Log: ~/claude_stab/speed/arm9_gate.txt
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm9_gate.txt; touch $LOG
cd $H
for N in $(seq 50 50 1150) 1199; do
  while true; do
    R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm9 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm9 exit" $H/arm9.log 2>/dev/null; then echo "A9_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    sleep 20
  done
  sleep 5
  { echo "=== $(date +%H:%M) arm9 label $N"; $PY scripts/arm8_gate.py $R/model_${N}_jit.pt $S/a9g_arm9_$N --jobs 4
    $PY tools/tb_raw.py $R "Curriculum/arm8_loaded/C_entry_vx,Curriculum/arm8_loaded/C_finish_frac,Curriculum/arm8_loaded/F_entry_vx,Curriculum/arm8_loaded/F_finish_frac,Curriculum/arm8_loaded/F_rough_seconds,Episode_Termination/fell_over,Loss/anchor_frac,Loss/anchor_dev_pre,Loss/anchor_dev_post" $N 2>&1 | tail -2; } >> $LOG 2>&1
done
echo A9_DONE >> $LOG
