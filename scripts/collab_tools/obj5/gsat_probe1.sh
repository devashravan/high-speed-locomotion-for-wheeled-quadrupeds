#!/usr/bin/env bash
# Training machine (4 Dec, objective 5 step 3a): first probe of the "legs fill what the wheels cannot give" teacher
# (gsat.py on m22). 4 settings + the folded policy f112 for comparison; dash at W 34 / 33 / 35 and the held-out
# 31 / 37 / 40; steady commands 3 / 4 / 5 at W 34; seeds 0-2. 18 jobs.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
P=$H/ckpt/pkg_m22
for v in "g1 37 0.6 2.0 5 0.20 0.95" "g2 38 0.6 2.0 5 0.20 0.95" "g3 37 0.6 1.5 8 0.20 0.95" "g4 36 0.6 2.0 5 0.25 0.95"; do
  set -- $v; mkdir -p $H/ckpt/pkg_w5_$1; cp $P/deploy.yaml $H/ckpt/pkg_w5_$1/
  $PY -W ignore gsat.py $P/final.pt $H/ckpt/pkg_w5_$1/final.pt $2 $3 $4 $5 $6 $7
done
echo "start $(date +%H:%M)" > gsat_probe1.log
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
L="g1=$H/ckpt/pkg_w5_g1 g2=$H/ckpt/pkg_w5_g2 g3=$H/ckpt/pkg_w5_g3 g4=$H/ckpt/pkg_w5_g4"
Z5_CELLS=dash0 $PY -W ignore zero5.py run $L 0-2 40,37,35,34,33,31 >> gsat_probe1.log 2>&1
for l in g1 g2 g3 g4; do cp zero5_$l.json zero5_${l}_dash.json; done
Z5_CELLS=cmd3,cmd4,cmd5,dash20 $PY -W ignore zero5.py run $L 0-2 34 >> gsat_probe1.log 2>&1
for l in g1 g2 g3 g4; do
  $PY -c "import json; json.dump(json.load(open('zero5_${l}_dash.json')) + json.load(open('zero5_$l.json')), open('zero5_$l.json', 'w'))"
  $PY zero5.py report $l >> gsat_probe1.log 2>&1
done
echo GSAT1_EXIT >> gsat_probe1.log
