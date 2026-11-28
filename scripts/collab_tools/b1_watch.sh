#!/usr/bin/env bash
# Objective B1 checkpoint tests (run AFTER training; 10 evaluator processes): per saved jit of run <name>, cap 7 flat
# 100 m, no push, 6 seeds, delay 0 / 10 / 20 / 30 ms. Columns: falls, self-contact runs, completed runs, held, peak,
# 100 m (finishers only), roll RMS, share of time in self-contact. -> speed/b1_<name>.txt
RN=$1
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; RITH=$H/rith; OUT=$H/speed/b1_$RN.txt; cd $H
: > $OUT
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN | tail -1)
LABS=""
n=0
for J in $(ls $R/model_*_jit.pt | sort -V); do
  M=$(basename $J | sed -n "s/^model_\([0-9]*\)_jit\.pt$/\1/p"); L=${RN}_$M
  P=$C/pkg_${L}_c70; mkdir -p $P; cp $J $P/model_jit.pt; rm -rf $P/params; cp -r $C/pkg_ys3_c70/params $P/
  LABS="$LABS $L"
  for lat in 0 10 20 30; do for s in 0 1 2 3 4 5; do
    O=speed/b1_ft/${L}_l${lat}_p0_s$s; rm -rf $O
    ( cd $RITH && PYTHONPATH=$RITH MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 $PY scripts/eval_scenario_dhav1w.py \
        --policy $P/model_jit.pt --name p --leg-curve measured --no-plot --seed 0 --noise-seed $s --obs-noise 1 \
        --heading-hold line --cmd-vel max 0 0 --distance 100 --latency-ms $lat --out $H/$O > /dev/null 2>&1 ) &
    n=$((n+1)); [ $((n % 10)) -eq 0 ] && wait
  done; done
done
wait
XT_LATS=0,10,20,30 $PY tools/delay_cmp.py speed/b1_ft $LABS 2>&1 | grep -v " 250 |" >> $OUT
echo "--- training read-outs (iteration: reward, drift from a1e_919 legs / wheels rmse, KL)" >> $OUT
grep -a "Mean reward\|jbc_rmse_non_legs\|jbc_rmse_non_wheels\|jbc_kl_non\|b1_lag_mismatch\|Mean episode length" $RN.log \
  | awk '{printf "%s ", $NF} NR%6==0 {print ""}' | awk 'NR%5==0' >> $OUT
echo "B1_WATCH_DONE $(date +%H:%M)" >> $OUT
