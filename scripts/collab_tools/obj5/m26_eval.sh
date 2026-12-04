#!/usr/bin/env bash
# Training machine (4 Dec, objective 5): evaluate the pure-RL arm m26 after training. Final checkpoint: every zero5 cell
# at W 35 / 34 / 33 + dash at held-out W 40 / 37 / 32 / 31; checkpoint 5900: dashes only. 12 seeds, 18 jobs.
set -u
H=$HOME/claude_stab; R=$H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until grep -a -q TRAIN_EXIT $H/m16p/m26.log 2>/dev/null; do sleep 30; done
L=$(ls -d $R/*_m26 | tail -1); K=$(ls $L | grep -o "model_[0-9]*_jit.pt" | sort -t_ -k2 -n | tail -1)
for pk in "final $K" "5900 model_5900_jit.pt"; do
  set -- $pk; mkdir -p $H/ckpt/pkg_m26_$1; cp $L/$2 $H/ckpt/pkg_m26_$1/final.pt; cp $H/ckpt/pkg_m22/deploy.yaml $H/ckpt/pkg_m26_$1/
done
echo "start $(date +%H:%M) final=$K" > m26_eval.log
gzip -9 -f $H/m16p/m26.log 2>/dev/null; touch $H/m16p/m26.log.gz
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
$PY -W ignore zero5.py run m26f=$H/ckpt/pkg_m26_final 0-11 35,34,33 >> m26_eval.log 2>&1
cp zero5_m26f.json zero5_m26f_band.json
Z5_CELLS=dash0 $PY -W ignore zero5.py run m26f=$H/ckpt/pkg_m26_final 0-11 40,37,32,31 >> m26_eval.log 2>&1
cp zero5_m26f.json zero5_m26f_held.json
$PY -c "import json; json.dump(json.load(open('zero5_m26f_band.json')) + json.load(open('zero5_m26f_held.json')), open('zero5_m26f.json', 'w'))"
Z5_CELLS=dash0,dash20 $PY -W ignore zero5.py run m2655=$H/ckpt/pkg_m26_5900 0-11 35,34,33 >> m26_eval.log 2>&1
$PY zero5.py report m26f >> m26_eval.log 2>&1
$PY zero5.py report m2655 >> m26_eval.log 2>&1
echo M25_EVAL_EXIT >> m26_eval.log
df -Pm / | tail -1 >> m26_eval.log
