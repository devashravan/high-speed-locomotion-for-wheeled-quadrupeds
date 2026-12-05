#!/usr/bin/env bash
# Does XT_OVERSPEED change anything in eval_obj4? Same seed, nominal vs osf1, cmd 6.5, 40 m; print knee speed stats.
H=$HOME/claude_stab; EV=$H/rith_hw; PY=$HOME/venvs/dhav/bin/python; PK=$H/ckpt/pkg_m36b_6997; O=$H/obj5/day1/osfdbg
rm -rf $O; mkdir -p $O
for v in "" "1"; do
  ( cd $EV && env XT_WHEEL_W=34 XT_LEG_BRAKE=mirror XT_OVERSPEED="$v" MUJOCO_GL=egl OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 \
    PYTHONPATH=$EV $PY -W ignore scripts/eval_obj4.py --policy $PK/final.pt --deploy-cfg $PK/deploy.yaml --name n$v --seed 0 \
    --noise-seed 0 --obs-noise 1 --leg-curve measured --no-plot --out $O/n$v --cmd-vel 6.5 0 0 --distance 60 \
    --heading-hold line > $O/n$v.log 2>&1 ) &
done
wait
$PY - <<'EOF'
import glob, numpy as np, os
O = os.path.expanduser("~/claude_stab/obj5/day1/osfdbg")
for n in ("n", "n1"):
    f = glob.glob(f"{O}/{n}/**/*.npz", recursive=True)
    print(n, [os.path.basename(x) for x in f])
    for x in f:
        z = np.load(x)
        print("   ", os.path.basename(x), {k: z[k].shape for k in list(z.files)[:40]})
EOF
grep -h "INFO\|leg\|actuator" $O/n.log | head -5
