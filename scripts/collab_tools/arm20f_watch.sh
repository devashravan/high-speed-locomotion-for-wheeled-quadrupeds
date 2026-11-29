#!/usr/bin/env bash
# Mars: arm 20f gates (ChatGPT round 26): launch imitation of teammate A's Robust3. From 20d @370, 75 updates, last label 444.
# Stop rules (round 26): 10 actor updates (label 385) launch BC error falling; 20 (395) error falling + pitch or
# acceleration better; 40 (415) noisy dip -2 deg and t4 -0.2 s, else stop. Per label: training stats (TensorBoard: launch
# BC error overall / hip / thigh / calf / wheel), actor drift vs 20d @370, stance_gate.sh (official + 10 noisy dashes at
# 1 s and 3 s stands, dip / launch + cruise thigh / cruise gap / t3-t4-t5; group E + obstacle wheel gap).
# 400 / 420 / 444: the official noise-free /93 too.
# Parent baseline: speed/sgate_a20d_370 (dip 11.9 official / 11.2 noisy, lthigh 0.54, cthigh 0.40, cgap 251). Log below.
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm20f_gate.txt; touch $LOG
cd $H
TAGS="Loss/launch_frac,Loss/launch_err_pre,Loss/launch_err_post,Loss/launch_err_hip,Loss/launch_err_thigh,Loss/launch_err_calf,Loss/launch_err_wheel,Loss/launch_bc,Loss/stand_bc,Episode_Termination/fell_over"
PARENT=$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-24_20-21-56_arm20d/model_370.pt
run_dir() { ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm20f 2>/dev/null | tail -1; }
for N in 375 380 385 390 395 400 405 410 415 420 430 440 444; do
  while true; do
    R=$(run_dir)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm20f exit" $H/arm20f.log 2>/dev/null && [ ! -f "$R/model_${N}_jit.pt" ]; then echo "A20F_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    [ -f $H/STOP_watch_arm20f ] && { echo "A20F_WATCH_STOPPED" >> $LOG; exit 0; }
    sleep 15
  done
  sleep 3
  L=arm20f_$N; P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/
  { echo "=== $(date +%H:%M) arm20f label $N"
    $PY tools/tb_raw.py $R "$TAGS" $N 2>&1 | tail -2
    $PY tools/actor_drift.py $R/model_${N}.pt $PARENT
    bash tools/stance_gate.sh a20f_$N $P/model_${N}_jit.pt
    case $N in 400|420|444)
      LAW=measured bash tools/deva_sweep.sh ${L}_off $P/model_${N}_jit.pt 5
      $PY tools/sweep93.py speed/deva_sweep ${L}_off_measured | head -1;;
    esac; } >> $LOG 2>&1
done
echo A20F_DONE >> $LOG
