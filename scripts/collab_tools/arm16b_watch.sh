#!/usr/bin/env bash
# Mars: arm 16b gates (ChatGPT round 10b). Resumed from 15b @250, checkpoints every 5 updates.
# Every 10 updates (260 ... 340): group E (18 runs: bars / steps / blocks / mixed / uneven) + self-collision margins + margin stats.
# 275 / 325: groups D + E, the payload gate with line hold, launch line, entry speed.
# 300 / 349: the full 93 cases (+ self-collision margins), the payload gate, launch line.
# Log: ~/claude_stab/speed/arm16b_gate.txt (mirrored).
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm16b_gate.txt; touch $LOG
cd $H
TAGS="Curriculum/a16b_margin_stats/active_frac,Curriculum/a16b_margin_stats/contact_frac,Curriculum/a16b_margin_stats/ep_min_clear_mm_obstacles,Curriculum/a16b_margin_stats/ep_contact_frac_obstacles,Episode_Reward/a16b_wheel_margin,Episode_Termination/fell_over"
run_dir() { ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm16b 2>/dev/null | tail -1; }
for N in 260 270 275 280 290 300 310 320 325 330 340 349; do
  while true; do
    R=$(run_dir)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm16b exit" $H/arm16b.log 2>/dev/null && [ ! -f "$R/model_${N}_jit.pt" ]; then echo "A16B_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    sleep 15
  done
  sleep 3
  L=arm16b_$N; P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/
  { echo "=== $(date +%H:%M) arm16b label $N"
    $PY tools/tb_raw.py $R "$TAGS" $N 2>&1 | tail -2
    case $N in
      300|349) G=""; T=${L};;
      275|325) G="D,E"; T=${L}DE;;
      *)       G="E"; T=${L}E;;
    esac
    if [ -z "$G" ]; then LAW=measured bash tools/deva_sweep.sh $L $P/model_${N}_jit.pt 4
    else LAW=measured bash tools/deva_sweep.sh $T $P/model_${N}_jit.pt 4 $G; fi
    $PY tools/sweep93.py speed/deva_sweep ${T}_measured | head -2
    $PY tools/selfcol_pairs.py speed/deva_sweep/${T}_measured | grep -E "SELF|min clear"
    case $N in 275|300|325|349)
      $PY scripts/arm8_gate.py $P/model_${N}_jit.pt $S/a16bg_$N --payload-adaptive --heading-hold line --jobs 4 --seeds 0 1 2 3 4 5 6 7 8 9
      $PY tools/launch_line.py $S/a16bg_$N/dash
      $PY tools/entry_speed.py $S/a16bg_$N;;
    esac; } >> $LOG 2>&1
done
echo A16B_DONE >> $LOG
