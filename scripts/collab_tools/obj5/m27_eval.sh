#!/usr/bin/env bash
# Training machine (4 Dec, objective 5): after m27 training, the full zero5 battery (all cells, W 35 / 34 / 33, 12
# seeds) on every saved m27 checkpoint, plus the dash at low wheel limits W 30 / 28 / 26 (m26's stride cliff below 30).
set -u
H=$HOME/claude_stab; R=$H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until grep -a -q TRAIN_EXIT $H/m16p/m27.log 2>/dev/null; do sleep 30; done
L=$(ls -d $R/*_m27 | tail -1)
echo "start $(date +%H:%M) run=$L" > m27_eval.log
gzip -9 -f $H/m16p/m27.log 2>/dev/null; touch $H/m16p/m27.log.gz
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
for K in $(ls $L | grep -o "model_[0-9]*_jit.pt" | sort -t_ -k2 -n -r); do
  it=$(echo $K | grep -o "[0-9]*")
  P=$H/ckpt/pkg_m27_$it; mkdir -p $P
  cp $L/$K $P/final.pt; cp $H/ckpt/pkg_m22/deploy.yaml $P/
  $PY -W ignore zero5.py run m27_$it=$P 0-11 35,34,33 >> m27_eval.log 2>&1
  cp zero5_m27_$it.json zero5_m27_${it}_band.json
  Z5_CELLS=dash0 $PY -W ignore zero5.py run m27_$it=$P 0-11 30,28,26 >> m27_eval.log 2>&1
  cp zero5_m27_$it.json zero5_m27_${it}_low.json
  $PY -c "import json; json.dump(json.load(open('zero5_m27_${it}_band.json')) + json.load(open('zero5_m27_${it}_low.json')), open('zero5_m27_$it.json', 'w'))"
  echo "DONE $it $(date +%H:%M)" >> m27_eval.log
done
echo M27_EVAL_EXIT >> m27_eval.log
df -Pm / | tail -1 >> m27_eval.log
