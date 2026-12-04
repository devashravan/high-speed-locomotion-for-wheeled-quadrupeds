#!/usr/bin/env bash
# Training machine (4 Dec, objective 5): after m34 (X6 k3 teacher, own calf-hip termination, flexion hinge), on every saved checkpoint: full zero5 battery (all cells incl.
# the new cmd6, W 35 / 34 / 33, 12 seeds), dash at W 30 / 28 / 26, steady commands 2-6 at W 28 (tracking on a slow
# wheel). 12 seeds everywhere. Ends with M34_EVAL_EXIT.
set -u
H=$HOME/claude_stab; R=$H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until grep -a -q TRAIN_EXIT $H/m16p/m34.log 2>/dev/null; do sleep 30; done
L=$(ls -d $R/*_m34 | tail -1)
echo "start $(date +%H:%M) run=$L" > m34_eval.log
gzip -9 -f $H/m16p/m34.log 2>/dev/null; touch $H/m16p/m34.log.gz
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
for K in $(ls $L | grep -o "model_[0-9]*_jit.pt" | sort -t_ -k2 -n -r); do
  it=$(echo $K | grep -o "[0-9]*")
  P=$H/ckpt/pkg_m34_$it; mkdir -p $P
  cp $L/$K $P/final.pt; cp $H/ckpt/pkg_m22/deploy.yaml $P/
  $PY -W ignore zero5.py run m34_$it=$P 0-11 35,34,33 >> m34_eval.log 2>&1
  cp zero5_m34_$it.json zero5_m34_${it}_band.json
  Z5_CELLS=dash0 $PY -W ignore zero5.py run m34_$it=$P 0-11 30,28,26 >> m34_eval.log 2>&1
  cp zero5_m34_$it.json zero5_m34_${it}_low.json
  Z5_CELLS=cmd2,cmd3,cmd4,cmd5,cmd6 $PY -W ignore zero5.py run m34_$it=$P 0-11 28 >> m34_eval.log 2>&1
  cp zero5_m34_$it.json zero5_m34_${it}_trk.json
  $PY -c "import json; json.dump(sum((json.load(open('zero5_m34_${it}_' + p + '.json')) for p in ('band', 'low', 'trk')), []), open('zero5_m34_$it.json', 'w'))"
  echo "DONE $it $(date +%H:%M)" >> m34_eval.log
done
echo M34_EVAL_EXIT >> m34_eval.log
df -Pm / | tail -1 >> m34_eval.log
