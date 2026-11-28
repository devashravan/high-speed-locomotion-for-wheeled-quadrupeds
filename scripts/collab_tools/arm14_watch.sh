#!/usr/bin/env bash
# Mars: arm 14 gates (ChatGPT round 4b) at labels 75/100/125/149 (= its updates 25/50/75/100 after resuming from arm 12 @50).
# Per label: (1) team eval group D only (23 runs, measured law) scored with sweep93.py; (2) mid-command tracking: standing start,
# flat, measured law, heading hold off, 10 s at commands 2.5 3.0 3.5 4.0 4.5 5.0 5.5, signed mean error over 4-8 s (and MAE);
# (3) the sprint / launch / payload gate (arm8_gate --payload-adaptive). Log: ~/claude_stab/speed/arm14_gate.txt (mirrored).
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm14_gate.txt; touch $LOG
cd $H
mid() {  # $1 = policy jit, $2 = out dir
  mkdir -p $2
  for c in 2.5 3.0 3.5 4.0 4.5 5.0 5.5; do
    ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
        scripts/eval_scenario_dhav1w.py --policy "$1" --name d --out $2/c${c/./} --cmd-vel $c 0 0 --duration 10 --seed 0 \
        --heading-hold off --leg-curve measured --no-plot > $2/c${c/./}.log 2>&1 ) &
    [ $(jobs -r | wc -l) -ge 3 ] && wait -n
  done
  wait
  $PY - $2 <<'EOF'
import glob, os, sys
import numpy as np
rows = []
for d in sorted(glob.glob(os.path.join(sys.argv[1], "c*"))):
    if not os.path.isdir(d):
        continue
    z = np.load(os.path.join(d, "timeseries.npz")); t, vx, cmd = z["t"], z["vx"], z["cmd_vx"]
    on = t[int(np.argmax(cmd > 0.05))]; w = (t >= on + 4) & (t <= on + 8)
    rows.append((float(cmd[w].mean()), float((vx[w] - cmd[w]).mean()), float(np.abs(vx[w] - cmd[w]).mean())))
print("mid-command  " + "  ".join(f"{c:.1f}:{s:+.2f}" for c, s, _ in rows) + f"   MAE mean {np.mean([m for *_, m in rows]):.3f}")
EOF
}
if [ ! -f $S/arm14_ref_done ]; then
  P=$H/ckpt/pkg_arm12_50_cap6
  { echo "=== $(date +%H:%M) reference arm 12 @50"; mid $P/model_50_jit.pt $S/a14mid_ref; } >> $LOG 2>&1 && touch $S/arm14_ref_done
fi
for N in 75 100 125 149; do
  while true; do
    R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm14 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm14 exit" $H/arm14.log 2>/dev/null; then echo "A14_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    sleep 20
  done
  sleep 5
  L=arm14_$N; P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/
  { echo "=== $(date +%H:%M) arm14 label $N"
    LAW=measured bash tools/deva_sweep.sh ${L}D $P/model_${N}_jit.pt 4 D
    $PY tools/sweep93.py speed/deva_sweep ${L}D_measured | head -2
    mid $P/model_${N}_jit.pt $S/a14mid_$N
    $PY scripts/arm8_gate.py $P/model_${N}_jit.pt $S/a10g_arm14_$N --payload-adaptive --jobs 3
    $PY tools/launch_line.py $S/a10g_arm14_$N/dash
    $PY tools/arm10_curves.py $R $N | tail -2; } >> $LOG 2>&1
done
echo A14_DONE >> $LOG
