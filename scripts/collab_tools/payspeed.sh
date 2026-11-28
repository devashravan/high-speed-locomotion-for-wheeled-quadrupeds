#!/usr/bin/env bash
# Mars CPU: 10 kg at whole-robot (0,0,+14) / (+7,0,+14) cm on 10 cm uneven (60 m, 20 m run-up), measured law,
# no heading hold, seeds 0-4, at each commanded speed. Usage: payspeed.sh <pkg_dir> <jit name> <out> <jobs> V1 [V2 ...]
# Answers: at what command does a policy survive the shared failure case? One line per run in <out>/table.txt.
set -u
PKG=$1; JIT=$2; OUT=$3; J=$4; shift 4
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; mkdir -p $OUT
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$H/rith OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
one() {
  V=$1; C=$2; DX=$3; S=$4; N=pay${C}_v${V}_s${S}
  cd $H/rith && $PY scripts/eval_scenario_dhav1w.py --policy $PKG/$JIT --name $N --out $OUT/$N --leg-curve measured \
    --cmd-vel $V 0 0 --heading-hold off --no-plot --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 \
    --payload-kg 10 --com-shift $DX 0 0.14 --seed $S > $OUT/$N.log 2>&1
  $PY -c "
import json,sys; m=json.load(open('$OUT/$N/metrics.json'))['metrics']
ok=m['completed'] and not m['fell'] and not m['self_collision'] and m['off_track_frac']==0
print('$N', 'PASS' if ok else 'FAIL', round(m['distance_m'],1), 'fell=%s self=%s off=%.3f' % (m['fell'], m['self_collision'], m['off_track_frac']))
" >> $OUT/table.txt 2>&1
}
export -f one; export OUT PKG JIT H PY
for V in "$@"; do for C in C F; do for S in 0 1 2 3 4; do
  DX=0; [ $C = F ] && DX=0.07; echo "$V $C $DX $S"; done; done; done | xargs -P $J -L 1 bash -c 'one "$@"' _
echo DONE >> $OUT/table.txt
