#!/usr/bin/env bash
# Day 1 timing fixture (Mars): command-7 dash, W 34, seed 0, measured legs + mirrored braking; checks applied-target ages.
H=$HOME/claude_stab; EV=$H/rith_hw; PY=$HOME/venvs/dhav/bin/python; PK=$H/ckpt/pkg_m36b_6997
O=$H/obj5/day1/fix; rm -rf $O; mkdir -p $O
run() { n=$1; shift
  ( cd $EV && env XT_WHEEL_W=34 XT_LEG_BRAKE=mirror MUJOCO_GL=egl OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$EV "$@" \
    $PY -W ignore scripts/eval_obj4.py --policy $PK/final.pt --deploy-cfg $PK/deploy.yaml --name $n --seed 0 --noise-seed 0 \
    --obs-noise 1 --leg-curve measured --no-plot --out $O/$n --cmd-vel 7 0 0 --distance 100 --heading-hold line $LATARGS > $O/$n.log 2>&1 ) & }
LATARGS="--latency-ms 0" run sham
LATARGS="--latency-ms 6" run lat6
LATARGS="--latency-ms 3" run jump XT_LAT_SCRIPT=3,20,6.0,0.2
LATARGS="--latency-ms 6" run miss1 XT_TICKMISS_AT=6.0
LATARGS="--latency-ms 6" run miss2 XT_TICKMISS_AT=6.0:2
LATARGS="--latency-ms 6" run rand2 XT_TICKMISS_P=0.02 XT_TICKMISS_SEED=0
wait
echo FIXTURE_DONE
