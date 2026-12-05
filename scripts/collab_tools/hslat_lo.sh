#!/usr/bin/env bash
# 5 Dec: find where m36b's rear-knee overspeed starts. Same setup as obj5/hslat.sh (evalhs_lat copy, measured legs,
# mirrored braking, W 34, flat, 10 s per command) at commands 5.0-6.0. Reuses the existing evalhs_lat (no re-copy).
H=$HOME/claude_stab
cd $H/evalhs_lat || exit 1
OUT=$H/speed/hs_measured; mkdir -p $OUT
POL=$H/ckpt/pkg_m36b_6997/final.pt; DEP=$H/ckpt/pkg_m36b_6997/deploy.yaml
run() { LAB=$1; shift
  ( export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONPATH=$PWD/scripts XT_LEG_BRAKE=mirror XT_WHEEL_W=34 "$@"
    rm -rf $OUT/$LAB
    $HOME/venvs/dhav/bin/python scripts/eval_policy_dhav1w.py --policy $POL --deploy-cfg $DEP --label $LAB --terrain flat \
      --axes forward --vx 5.0 5.25 5.5 5.75 6.0 --duration 10 --transient 3 --leg-curve measured --out $OUT/$LAB > $OUT/$LAB.log 2>&1
    echo "$LAB exit $?" >> $OUT/$LAB.log ) }
run p0_m36b_6997_lo_lat0 XT_LAT_MS=0,0 &
run p0_m36b_6997_lo_lat0-20 XT_LAT_MS=0,20 XT_LAT_TAU_MS=100 XT_LAT_SEED=1 &
run p0_m36b_6997_lo_lat0-20s2 XT_LAT_MS=0,20 XT_LAT_TAU_MS=100 XT_LAT_SEED=2 &
wait
echo HSLAT_LO_EXIT
