#!/usr/bin/env bash
# Objective B2 checkpoint tests (after training; 10 evaluator processes): per saved jit of run <name>, cap 7 flat 100 m,
# 6 seeds: no push at 0 / 30 ms, PS push (250 N x 0.1 s, 3 alternating) at 0 / 30 ms. -> speed/b2_<name>.txt
RN=$1
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; RITH=$H/rith; OUT=$H/speed/b2_$RN.txt; cd $H
: > $OUT
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN | tail -1)
LABS=""; n=0
for J in $(ls $R/model_*_jit.pt | sort -V); do
  M=$(basename $J | sed -n "s/^model_\([0-9]*\)_jit\.pt$/\1/p"); L=${RN}_$M
  P=$C/pkg_${L}_c70; mkdir -p $P; cp $J $P/model_jit.pt; rm -rf $P/params; cp -r $C/pkg_ys3_c70/params $P/
  LABS="$LABS $L"
  for lat in 0 30; do for pf in 0 250; do for s in 0 1 2 3 4 5; do
    O=speed/b2_ft/${L}_l${lat}_p${pf}_s$s; rm -rf $O
    PUSH=""; [ $pf -gt 0 ] && PUSH="--push-force $pf --push-dur 0.1 --push-count 3 --push-side alternate"
    ( cd $RITH && PYTHONPATH=$RITH MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 $PY scripts/eval_scenario_dhav1w.py \
        --policy $P/model_jit.pt --name p --leg-curve measured --no-plot --seed 0 --noise-seed $s --obs-noise 1 \
        --heading-hold line --cmd-vel max 0 0 --distance 100 --latency-ms $lat $PUSH --out $H/$O > /dev/null 2>&1 ) &
    n=$((n+1)); [ $((n % 10)) -eq 0 ] && wait
  done; done; done
done
wait
XT_LATS=0,30 $PY tools/delay_cmp.py speed/b2_ft $LABS >> $OUT 2>&1
echo "--- training read-outs (every 10th logged block)" >> $OUT
grep -a "b2_fast_share\|b2_vx_at_push\|b2_win_abs_vy\|b2_win_abs_roll_deg\|b2_win_dip\|b1_contact_fail\|jbc_rmse_non_legs" $RN.log \
  | awk '{printf "%s=%s ", $(NF-1), $NF} NR%7==0 {print ""}' | awk 'NR%10==1' >> $OUT
echo "B2_WATCH_DONE $(date +%H:%M)" >> $OUT
