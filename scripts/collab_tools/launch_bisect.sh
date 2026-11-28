#!/usr/bin/env bash
# Mars: forward-high 10 kg launch, the arm8_gate payF case (flat 20 m run-up, then 10 cm uneven, line hold, measured law),
# seed 0 only (the launch is identical on every seed), at commands 5.0 and 6.0, across checkpoints.
# Usage: launch_bisect.sh <out tag> <label:jit> [<label:jit> ...]   Prints fell / distance / peak pitch in the first 3 s.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; OUT=$H/speed/lbis_$1; shift; mkdir -p $OUT
for spec in "$@"; do
  L=${spec%%:*}; J=${spec#*:}
  for c in 5 6; do
    ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
        scripts/eval_scenario_dhav1w.py --policy "$J" --name f --out $OUT/${L}_c$c --leg-curve measured --cmd-vel $c 0 0 \
        --heading-hold line --no-plot --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 \
        --payload-kg 10 --com-shift 0.07 0 0.14 --seed 0 > $OUT/${L}_c$c.log 2>&1 ) &
    [ $(jobs -r | wc -l) -ge 2 ] && wait -n
  done
done
wait
$PY - $OUT <<'EOF'
import glob, json, os, sys
import numpy as np
for d in sorted(glob.glob(os.path.join(sys.argv[1], "*_c*"))):
    if not os.path.isdir(d):
        continue
    m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
    z = np.load(os.path.join(d, "timeseries.npz"))
    t, p = z["t"] - z["t"][0], np.degrees(z["pitch"])
    early = t < 3.0 + (t[np.argmax(z["cmd_vx"] > 0.05)] if (z["cmd_vx"] > 0.05).any() else 0)
    print(f"bisect {os.path.basename(d):14s} fell={str(m['fell']):5s} dist {m.get('distance_m', 0):5.1f} m  "
          f"peak pitch first 3 s {p[early].max():+5.1f} deg")
EOF
