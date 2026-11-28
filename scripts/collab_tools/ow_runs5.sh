#!/usr/bin/env bash
# Step 2 pre-check (no training): is the front-shift teacher (FX7 g0.5 on probe 1185) safe with a front-centre 10 kg
# load on OTHER ground and commands? Flat at max / 4 / 2 m/s, uneven 6 cm at max, seeds 0-2, wrapped vs unwrapped.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
O=$H/speed/ow; OUT=$H/speed/ow5.txt; : > $OUT
B=$C/pkg_2026-11-27_14-20-03_c1p1_1185_c70/model_jit.pt; W=$C/ow_p1185_FX7g0.5/model_jit.pt
run() {
  local L="$1" Jp="$2" n="$3"; shift 3
  mkdir -p $O/$L
  [ -f "$O/$L/$n/metrics.json" ] && [ -f "$O/$L/$n/timeseries.npz" ] && return
  rm -rf "$O/$L/$n"
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY scripts/eval_scenario_dhav1w.py --policy "$Jp" --name c --out "$O/$L/$n" --heading-hold line \
      --leg-curve measured --no-plot "$@" > "$O/$L/$n.log" 2>&1 ) &
}
X="--payload-kg 10 --com-shift 0.07 0 0.14 --obs-noise 1 --distance 100 --duration 90"
for pair in base:$B FX7g0.5:$W; do
  L=p1185_${pair%%:*}; J=${pair#*:}
  for s in 0 1 2; do
    run $L $J "Q__x+7__flatmax__s$s" --seed $s --noise-seed $s --cmd-vel max 0 0 $X
    run $L $J "Q__x+7__flat4__s$s" --seed $s --noise-seed $s --cmd-vel 4.0 0 0 $X
    run $L $J "Q__x+7__flat2__s$s" --seed $s --noise-seed $s --cmd-vel 2.0 0 0 $X
    run $L $J "Q__x+7__uneven__s$s" --seed $s --noise-seed $s --cmd-vel max 0 0 --terrain uneven --terrain-height 0.06 $X
    run $L $J "Q__none__flatmax__s$s" --seed $s --noise-seed $s --cmd-vel max 0 0 --obs-noise 1 --distance 100
  done
done
wait
$PY -W ignore tools/ow_sum.py $O 2>&1 | grep "label\|Q__" >> $OUT
$PY - >> $OUT <<'EOF'
import glob, json, os
import numpy as np
for lab in ("p1185_base", "p1185_FX7g0.5"):
    for case in ("Q__x+7__flatmax", "Q__x+7__flat4", "Q__x+7__flat2", "Q__x+7__uneven", "Q__none__flatmax"):
        r = [json.load(open(f))["metrics"] for f in sorted(glob.glob(f"speed/ow/{lab}/{case}__s*/metrics.json"))]
        if r:
            print(f"{lab:16s} {case:18s} peak {np.mean([m.get('vx_peak') or np.nan for m in r]):5.2f} held {np.mean([m.get('vx_held') or np.nan for m in r]):5.2f} "
                  f"time {np.mean([m.get('dash_time_s') or np.nan for m in r]):6.2f} falls {sum(bool(m.get('fell')) for m in r)} self {sum(bool(m.get('self_collision')) for m in r)} body {sum(bool(m.get('body_contact')) for m in r)} n {len(r)}")
EOF
echo OW5_DONE >> $OUT
