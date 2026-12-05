#!/usr/bin/env bash
# 5 Dec 19:15 (the team lead): vx tracking of m38 @7296 and the teammate's d1b @199 at commands -1 1 2 3 4 5 6 7,
# actuator latency 0 and 20 ms. Flat, measured leg curve, mirrored braking, W34, 10 s per command, 3 s transient.
H=$HOME/claude_stab; cd $H/evalhs_lat
O=$H/speed/hs_measured/vxs_5dec; mkdir -p $O
for p in m38_7296 d1b_199; do for L in 0 20; do
  P=$H/ckpt/pkg_$p
  ( export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONPATH=$PWD/scripts XT_LEG_BRAKE=mirror XT_WHEEL_W=34 XT_LAT_MS=$L,$L
    nice -n 5 $HOME/venvs/dhav/bin/python scripts/eval_policy_dhav1w.py --policy $P/final.pt --deploy-cfg $P/deploy.yaml --label ${p}_L$L --terrain flat --axes forward --vx -1 1 2 3 4 5 6 7 --duration 10 --transient 3 --leg-curve measured --out $O/${p}_L$L > $O/${p}_L$L.log 2>&1 ) &
done; done
wait
echo VXS_EXIT > $O/done
