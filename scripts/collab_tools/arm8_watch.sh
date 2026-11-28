#!/usr/bin/env bash
# Mars: GPT's round-66 gate (scripts/arm8_gate.py: standing 100 m + 10 kg at (0,0,+14) / (+7,0,+14) cm on 10 cm uneven,
# seeds 0-4, measured law, no heading hold, Stab2-250's params) on Stab2-250 once, then on every saved label of run arm8.
# At most 6 evaluator processes. Log: ~/claude_stab/speed/arm8_gate.txt
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm8_gate.txt; touch $LOG
cd $H
if [ ! -d $S/a8g_stab2_250 ]; then
  { echo "=== $(date +%H:%M) Stab2-250"; $PY scripts/arm8_gate.py $H/ckpt/pkg_stab2_250_cap6/model_250_jit.pt $S/a8g_stab2_250 --jobs 6; } >> $LOG 2>&1
fi
for N in $(seq 50 50 1150) 1199; do
  while true; do
    R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm8 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm8 exit" $H/arm8.log 2>/dev/null; then echo "A8_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    sleep 20
  done
  sleep 5
  { echo "=== $(date +%H:%M) arm8 label $N"; $PY scripts/arm8_gate.py $R/model_${N}_jit.pt $S/a8g_arm8_$N --jobs 6
    $PY tools/tb_raw.py $R "Curriculum/arm8_loaded/C_entry_frac,Curriculum/arm8_loaded/C_entry_vx,Curriculum/arm8_loaded/C_rough_fast_frac,Curriculum/arm8_loaded/C_finish_frac,Curriculum/arm8_loaded/F_entry_vx,Curriculum/arm8_loaded/F_finish_frac,Episode_Termination/fell_over" $N 2>&1 | tail -2; } >> $LOG 2>&1
done
echo A8_DONE >> $LOG
