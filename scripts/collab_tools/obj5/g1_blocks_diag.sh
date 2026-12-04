#!/usr/bin/env bash
# Training machine (4 Dec, objective 5): why does teacher g1 not finish the 10 cm blocks course at W 33? Re-run the
# failing seeds (0 3 5 7 9 11) and two passing ones (1 2) at W 33 with full traces and the policy input dumped, for g1
# and m22 (same seeds, same wheel). Traces in obj5/diag_blocks/<label>_s<seed>/.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/rith_slope
OUT=$H/obj5/diag_blocks; mkdir -p $OUT
run() {   # label pkg seed
  XT_WHEEL_W=33 XT_LEG_BRAKE=mirror XT_DUMP_OBS=1 PYTHONPATH=$H/rith_slope OMP_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 \
    $PY -W ignore scripts/eval_obj4.py --policy $2/final.pt --deploy-cfg $2/deploy.yaml --name blocks10 --seed $3 --noise-seed $3 \
    --obs-noise 1 --leg-curve measured --no-plot --out $OUT/$1_s$3 --cmd-vel 7 0 0 --distance 100 --heading-hold line \
    --latency-ms 0 --terrain blocks --terrain-height 0.10 > /dev/null 2>&1
}
export -f run; export H PY OUT
for s in 0 1 2 3 5 7 9 11; do echo "g1 $H/ckpt/pkg_w5_g1 $s"; echo "m22 $H/ckpt/pkg_m22 $s"; done | xargs -P 16 -L 1 bash -c 'run "$0" "$1" "$2"'
cd $OUT && tar czf ../diag_blocks.tgz --exclude="*.png" . && echo DIAG_EXIT
