#!/usr/bin/env bash
# Mars (CPU only), after queue 7:
#  1. the deva-split-arch sweep on the MEASURED leg law for Stab2-250 (proxy: same sweep script and summary, run
#     from teammate A's evaluator tree; tools/deva_sweep.sh LAW=measured);
#  2. the critic warm-up test: MeasFastF25 against MeasFastF100 at EQUAL live updates (1, 6, 11, 26, 50): measured
#     100 m (seed 0) and the tracking table. Both runs: estimator LR 0, 50 live updates, save every 5.
# Log: ~/claude_stab/speed/f25_f100.txt ; sweep summary: speed/deva_sweep/stab2_250_measured/summary.md
H=$HOME/claude_stab; cd $H; S=$H/speed; T=$H/tools; PY=$HOME/venvs/dhav/bin/python
while ! grep -q "measfastf100 exit" $H/measfastf100.log 2>/dev/null; do sleep 10; done
LAW=measured bash $T/deva_sweep.sh stab2_250 $H/ckpt/pkg_stab2_250_cap6/model_250_jit.pt 20
R25=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_measfastf25 | tail -1)
R100=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_measfastf100 | tail -1)
LOG=$S/f25_f100.txt; : > $LOG
dash() {  # <jit> <out dir>
  ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
      scripts/eval_scenario_dhav1w.py --policy "$1" --name d --out "$2" --cmd-vel 6.0 0 0 --distance 100 --seed 0 \
      --heading-hold off --leg-curve measured --no-plot > "$2.log" 2>&1 ) &
}
for pair in 25:100 30:105 35:110 50:125 74:149; do
  a=${pair%%:*}; b=${pair#*:}
  rm -rf $S/fd_f25_${a}_0 $S/fd_f100_${b}_0
  dash $R25/model_${a}_jit.pt $S/fd_f25_${a}_0
  dash $R100/model_${b}_jit.pt $S/fd_f100_${b}_0
done
wait
for pair in 25:100 30:105 35:110 50:125 74:149; do
  a=${pair%%:*}; b=${pair#*:}
  { echo "=== live updates $((a - 24)): F25 label $a | F100 label $b"
    $PY $T/dash_times.py $S/fd_ f25_$a f100_$b
    bash $T/track_eval.sh --jit f25_$a $R25/model_${a}_jit.pt
    bash $T/track_eval.sh --jit f100_$b $R100/model_${b}_jit.pt; } >> $LOG 2>&1
done
echo POST7_DONE >> $LOG
