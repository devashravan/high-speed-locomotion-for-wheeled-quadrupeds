#!/usr/bin/env bash
# Mars: arm 20 gates (ChatGPT rounds 15 + 17). Resumed from 16b @349; checkpoints every 5 updates, last label 448.
# 375 / 400 / 425 / 448: curriculum stats (TensorBoard) + distribution gate v2 (launch, bumps bare / centred / forward-high on
# paired seeds, noisy D/E). 400 / 448: the official noise-free /93 too. Log: ~/claude_stab/speed/arm19_gate.txt (mirrored).
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm20_gate.txt; touch $LOG
cd $H
TAGS="Curriculum/a19_levels/uneven_level,Curriculum/a19_levels/uneven_success_fh,Curriculum/a19_levels/uneven_success_c,Curriculum/a19_levels/uneven_success_full_fh,Curriculum/a20_stats/latched_frac_of_rough,Curriculum/a20_stats/cost_when_latched,Curriculum/a20_stats/cmd_gap_when_latched,Episode_Termination/fell_over"
run_dir() { ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm20 2>/dev/null | tail -1; }
for N in 375 400 425 448; do
  while true; do
    R=$(run_dir)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm20 exit" $H/arm20.log 2>/dev/null && [ ! -f "$R/model_${N}_jit.pt" ]; then echo "A20_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    sleep 15
  done
  sleep 3
  L=arm20_$N; P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/
  { echo "=== $(date +%H:%M) arm20 label $N"
    $PY tools/tb_raw.py $R "$TAGS" $(seq -s, $((N-20)) 5 $N) 2>&1 | tail -6
    bash tools/dist_gate.sh a20_$N $P/model_${N}_jit.pt
    case $N in 400|448)
      LAW=measured bash tools/deva_sweep.sh ${L}_off $P/model_${N}_jit.pt 5
      $PY tools/sweep93.py speed/deva_sweep ${L}_off_measured | head -1
      $PY tools/selfcol_pairs.py speed/deva_sweep/${L}_off_measured | tail -1;;
    esac; } >> $LOG 2>&1
done
echo A20_DONE >> $LOG
