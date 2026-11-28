#!/usr/bin/env bash
# Mars: arm 20e gates (ChatGPT round 24). From 20d @370, 100 updates, checkpoints every 5, last label 469.
# Stages by this run's update: 0-25 launch dip only (labels 371-395), 25-50 + launch thigh (396-420), 50-100 + cruise thigh,
# wheel gap, front thigh / calf anchor 0 (421-469). Per label: training stats (TensorBoard), actor drift vs 20d @370,
# stance_gate.sh (official + 10 noisy dashes at 1 s and 3 s stands, launch dip / launch + cruise thigh p95 / cruise gap /
# time to 3-4-5 m/s; group E + obstacle wheel gap). 395 / 420 / 469: the official noise-free /93 too.
# Parent baseline: speed/sgate_a20d_370 (dip 11.9 official / 11.2 noisy, lthigh 0.54, cthigh 0.40, cgap 251). Log below.
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm20e_gate.txt; touch $LOG
cd $H
TAGS="Curriculum/a20e_stats/launch_pitch_peak_deg,Curriculum/a20c_stats/dip_active_frac,Curriculum/a20c_stats/dip_cost_when_active,Curriculum/a20c_stats/lthigh_cost_when_active,Curriculum/a20c_stats/cthigh_cost_when_active,Curriculum/a20c_stats/gap_cost_when_active,Loss/stand_bc,Episode_Termination/fell_over"
PARENT=$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-24_20-21-56_arm20d/model_370.pt
run_dir() { ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm20e 2>/dev/null | tail -1; }
for N in 375 380 385 390 395 400 405 410 420 425 430 440 450 460 469; do
  while true; do
    R=$(run_dir)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm20e exit" $H/arm20e.log 2>/dev/null && [ ! -f "$R/model_${N}_jit.pt" ]; then echo "A20E_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    [ -f $H/STOP_watch_arm20e ] && { echo "A20E_WATCH_STOPPED" >> $LOG; exit 0; }
    sleep 15
  done
  sleep 3
  L=arm20e_$N; P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/
  { echo "=== $(date +%H:%M) arm20e label $N"
    $PY tools/tb_raw.py $R "$TAGS" $N 2>&1 | tail -2
    $PY tools/actor_drift.py $R/model_${N}.pt $PARENT
    bash tools/stance_gate.sh a20e_$N $P/model_${N}_jit.pt
    case $N in 395|420|469)
      LAW=measured bash tools/deva_sweep.sh ${L}_off $P/model_${N}_jit.pt 5
      $PY tools/sweep93.py speed/deva_sweep ${L}_off_measured | head -1;;
    esac; } >> $LOG 2>&1
done
echo A20E_DONE >> $LOG
