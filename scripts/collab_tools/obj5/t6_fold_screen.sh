#!/usr/bin/env bash
# Mars (4 Dec, after m29 stage 1): is the rear calf-hip fold (knee past its no-load speed under the organiser's
# mirrored braking) already in the TEACHER T6, and how often in m26 / model_5500? 12 seeds, dash0 + push at W 34 / 33,
# dash0 at W 30 / 28. Evaluator default (zero5: measured leg curve, XT_LEG_BRAKE=mirror). Ends with T6FOLD_EXIT.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
P=$H/ckpt/pkg_t6k2; mkdir -p $P
cp $H/m16p/checkpoints/teachers/t6k2_for_m29.pt $P/final.pt; cp $H/ckpt/pkg_m22/deploy.yaml $P/
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > t6fold.log
Z5_CELLS=dash0,push $PY -W ignore zero5.py run t6f=$P 0-11 34,33 >> t6fold.log 2>&1
cp zero5_t6f.json zero5_t6f_band.json
Z5_CELLS=dash0 $PY -W ignore zero5.py run t6f=$P 0-11 30,28 >> t6fold.log 2>&1
cp zero5_t6f.json zero5_t6f_low.json
Z5_CELLS=dash0 $PY -W ignore zero5.py run m26f=$H/ckpt/pkg_m26_6000 x55f=$H/ckpt/pkg_x5500 0-11 30,28 >> t6fold.log 2>&1
$PY -c "import json; json.dump(sum((json.load(open('zero5_t6f_' + p + '.json')) for p in ('band', 'low')), []), open('zero5_t6f.json', 'w'))"
echo T6FOLD_EXIT >> t6fold.log
df -Pm / | tail -1 >> t6fold.log
