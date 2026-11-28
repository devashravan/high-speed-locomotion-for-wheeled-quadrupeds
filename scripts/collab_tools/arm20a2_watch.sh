#!/usr/bin/env bash
# Mars: arm 20a' gates (ChatGPT round 16). From 16b @349; checkpoints every 5, last label 448.
# Labels 375 385 400 410 425 435 448: training stance stats (TensorBoard) + stance_gate.sh (official dash + 10 noisy dashes:
# time / cruise / peak / launch height / front-thigh p95 / flat wheel gap / duty / flight / stride; group E + obstacle wheel
# gap). 400 / 448: the official noise-free /93 too. Parent baseline: speed/sgate_p16b_349.txt. Log: speed/arm20a_gate.txt.
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm20a2_gate.txt; touch $LOG
cd $H
TAGS="Curriculum/a20a_stats/hmin_mean,Curriculum/a20a_stats/dmin_mean,Curriculum/a20a_stats/dqmax_mean,Curriculum/a20a_stats/launch_active_frac,Curriculum/a20a_stats/launch_cost_when_active,Curriculum/a20a_stats/tuck_cost_when_active,Curriculum/a20a_stats/thigh_cost_when_active"
run_dir() { ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm20a2 2>/dev/null | tail -1; }
for N in 375 385 395 400 410 423; do
  while true; do
    R=$(run_dir)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm20a2 exit" $H/arm20a2.log 2>/dev/null && [ ! -f "$R/model_${N}_jit.pt" ]; then echo "A20A2_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    sleep 15
  done
  sleep 3
  L=arm20a2_$N; P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/
  { echo "=== $(date +%H:%M) arm20a2 label $N"
    $PY tools/tb_raw.py $R "$TAGS" $N 2>&1 | tail -2
    bash tools/stance_gate.sh a20a2_$N $P/model_${N}_jit.pt
    case $N in 400|423)
      LAW=measured bash tools/deva_sweep.sh ${L}_off $P/model_${N}_jit.pt 5
      $PY tools/sweep93.py speed/deva_sweep ${L}_off_measured | head -1;;
    esac; } >> $LOG 2>&1
done
echo A20A2_DONE >> $LOG
