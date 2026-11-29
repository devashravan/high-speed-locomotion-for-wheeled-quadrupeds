#!/usr/bin/env bash
# Mars: the overnight watcher of one long run (24 Nov). For every label in the list (waits for model_N_jit.pt):
#   1. TensorBoard block means of the signals the team lead watches (tools/tb_blocks.py): speed exam, mean terrain level,
#      fall fraction, terrain speed caps, gait template stats;
#   2. tools/night_eval.sh cases (100 m, sideways 10 kg y7 / corner no hold, 10 cm step), at most 4 processes;
#   3. the measured-law PS suite (32 cases, 4 processes), after step 2 (never both at once: at most 4 evaluators).
# Usage: night_watch.sh <run> "<labels>"        Log: ~/claude_stab/speed/watch_<run>.txt
set -u
H=$HOME/claude_stab; S=$H/speed; T=$H/tools; PY=$HOME/venvs/dhav/bin/python
RUN="$1"; LIST="$2"; LOG=$S/watch_$RUN.txt; touch $LOG
TAGS="Curriculum/speed_levels/speed_cap_x,Curriculum/terrain_levels/mean,Episode_Termination/fell_over,Curriculum/terrain_levels/fall_frac/flat,Curriculum/terrain_levels/fall_frac/obstacles,Curriculum/terrain_levels/fall_frac/random_rough,Curriculum/terrain_target_caps/cap/obstacles,Curriculum/terrain_target_caps/cap/random_rough,Curriculum/terrain_target_caps/cap/hf_pyramid_slope,Curriculum/terrain_target_caps/cap/hf_pyramid_slope_inv,Curriculum/speed_levels/atcap_abs_err,Train/mean_reward,Loss/kl_total,Loss/learning_rate,Policy/mean_std"
for N in $LIST; do
  while true; do
    R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RUN 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "$RUN exit" $H/$RUN.log 2>/dev/null; then
      sleep 20; [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
      echo "WATCH_DONE (no checkpoint $N)" >> $LOG; exit 0
    fi
    sleep 30
  done
  { echo "=== $(date +%H:%M) $RUN label $N: TensorBoard, blocks of 250 updates"
    B=""; for a in $(seq 0 250 $N); do b=$((a + 250)); [ $b -gt $((N + 1)) ] && b=$((N + 1)); [ $a -lt $b ] && B="$B,$a:$b"; done
    $PY $T/tb_blocks.py $R "$TAGS" "${B#,}" 2>&1 | cut -c1-200
    $PY $T/tb_blocks.py $R "half_bound/eligible_steps,half_bound/score_sum,half_bound/paid_sum,half_bound/air_sum,gait_template/eligible_steps,gait_template/score_sum,gait_template/air_sum" "${B#,}" 2>&1 | grep -v "^scalar" | cut -c1-200
  } >> $LOG 2>&1
  NE_JOBS=4 bash $T/night_eval.sh $RUN "$N" > /dev/null 2>&1
  { grep -A5 "$RUN $N\$" $S/night_$RUN.txt | tail -5 | cut -c1-170
    P=$H/ckpt/pkg_${RUN}_${N}_cap6
    [ -s $S/psM_${RUN}_$N.txt ] || PS_LAW=measured PS_PY=$PY PS_RITH=$H/rith bash $T/ps_suite.sh $P/model_${N}_jit.pt $S/psM_${RUN}_$N 6.0 4 > $S/psM_${RUN}_$N.txt 2>&1
    echo "PS suite (measured, 32 cases): $(grep GATE $S/psM_${RUN}_$N.txt)"
    grep FAIL $S/psM_${RUN}_$N.txt | grep -v GATE | cut -c1-110; } >> $LOG 2>&1
done
echo WATCH_DONE >> $LOG
