#!/usr/bin/env bash
H=$HOME/claude_stab; O=$H/obj5
until grep -q TRAIN_EXIT $H/m16p/m38.log 2>/dev/null; do sleep 30; done
D=$(ls -d $H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m38 | tail -1)
IT=$(ls $D/model_*_jit.pt | sed "s#.*model_##; s#_jit.pt##" | sort -n | tail -1)
echo "final $IT" > $O/day1/m38chk.out
F=nominal,miss2,tick2,drift100,jump,kp1.2,kp1.2kd1.2,osf1lat6,real,realsag,weakbatt
bash $O/day1/m37_check.sh m38 $IT $F 6.5,7.0 14 >> $O/day1/m38chk.out 2>&1
P=$H/ckpt/pkg_m38_$IT
cd $H/evalhs_lat
( export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONPATH=$PWD/scripts XT_LEG_BRAKE=mirror XT_WHEEL_W=34 XT_LAT_MS=0,0
  $HOME/venvs/dhav/bin/python scripts/eval_policy_dhav1w.py --policy $P/final.pt --deploy-cfg $P/deploy.yaml --label sw_m38 --terrain flat --axes forward --vx -1 0 1 2 3 4 5 6 6.5 7 --duration 10 --transient 3 --leg-curve measured --out $H/speed/hs_measured/sw_m38_$IT > $H/speed/hs_measured/sw_m38.log 2>&1 )
cd $O
export Z5_PY=$HOME/venvs/dhav/bin/python Z5_EV=$H/rith_slope Z5_JOBS=12 MUJOCO_GL=egl PYTHONUTF8=1
nice -n 5 $Z5_PY -W ignore zero5.py run sk_m38=$P 0-11 34 > day1/skills_m38.log 2>&1
echo M38CHK_EXIT >> $O/day1/m38chk.out
