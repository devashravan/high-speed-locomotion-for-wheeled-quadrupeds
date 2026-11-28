#!/usr/bin/env bash
# Planning facts for the 1076 step (no training, Mars, 16 jobs): what the distilled student c2a @1200 does on
#  (a) the full C screen (9 PS COMs x bars / uneven, delays, flat peak)  -> speed/c1s_c2a_1200
#  (b) FLAT with 10 kg at the 9 PS COMs at full command, vs b1d_1076     -> speed/m1pre/<label>/
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
OUT=$H/speed/m1_pre.txt; : > $OUT
S=$C/pkg_2026-11-27_18-04-07_c2a_1200_c70/model_jit.pt; B=$C/pkg_b1d_1076_c70/model_jit.pt
[ -f $S ] || { echo "missing $S" >> $OUT; exit 1; }
bash tools/c1_screen.sh c2a_1200 $S 16 >> $OUT 2>&1
$PY tools/c1_sum.py b1d_1076 p1185 c2a_1200 >> $OUT 2>&1
O=$H/speed/m1pre
declare -A COM=( [c0]="0 0 0.14" [x+7]="0.07 0 0.14" [x-7]="-0.07 0 0.14" [y+7]="0 0.07 0.14" [y-7]="0 -0.07 0.14"
                 [cFL]="0.07 0.07 0.14" [cFR]="0.07 -0.07 0.14" [cRL]="-0.07 0.07 0.14" [cRR]="-0.07 -0.07 0.14" )
for pair in b1d_1076:$B c2a_1200:$S; do
  L=${pair%%:*}; J=${pair#*:}; mkdir -p $O/$L
  for p in c0 x+7 x-7 y+7 y-7 cFL cFR cRL cRR; do for s in 0 1 2; do
    n="Q__${p}__flat__s$s"
    [ -f "$O/$L/$n/metrics.json" ] && continue
    ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
        $PY scripts/eval_scenario_dhav1w.py --policy $J --name c --out $O/$L/$n --distance 100 --heading-hold line \
        --leg-curve measured --no-plot --obs-noise 1 --seed $s --noise-seed $s --cmd-vel max 0 0 --payload-kg 10 --com-shift ${COM[$p]} > $O/$L/$n.log 2>&1 ) &
    while [ "$(jobs -rp | wc -l)" -ge 16 ]; do wait -n; done
  done; done
done
wait
$PY -W ignore tools/ow_sum.py $O >> $OUT 2>&1
find $O speed/c1s_c2a_1200 -name "*.log" -delete
echo M1PRE_DONE >> $OUT
