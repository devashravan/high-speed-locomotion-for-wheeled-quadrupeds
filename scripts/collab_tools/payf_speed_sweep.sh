#!/usr/bin/env bash
# Mars (ChatGPT round 13): does slowing down solve the forward-high 10 kg bumps failure? The dist-gate bumps case (20 m run-up,
# 10 cm uneven, line hold, obs-noise 1, terrain seeds 0-4 x noise seeds 100-101) at commands 3.0 3.5 4.0 4.5 5.0 (and 6.0).
# Usage: payf_speed_sweep.sh <tag> <policy jit (absolute)>   -> speed/pfs_<tag>/ and a per-command summary
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; O=$H/speed/pfs_$1; J=$2; mkdir -p $O
for c in 3.0 3.5 4.0 4.5 5.0 6.0; do
  for ts in 0 1 2 3 4; do
    for ns in 100 101; do
      n=c${c}_t${ts}_s$ns
      [ -f $O/$n/metrics.json ] && continue
      ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
          scripts/eval_scenario_dhav1w.py --policy "$J" --name f --out $O/$n --leg-curve measured --heading-hold line --no-plot \
          --obs-noise 1 --cmd-vel $c 0 0 --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 --seed $ts \
          --noise-seed $ns --payload-kg 10 --com-shift 0.07 0 0.14 > $O/$n.log 2>&1 ) &
      [ $(jobs -r | wc -l) -ge 3 ] && wait -n
    done
  done
done
wait
$PY - $O <<'EOF'
import glob, json, os, sys
from collections import defaultdict
import numpy as np
g = defaultdict(list)
for d in sorted(glob.glob(os.path.join(sys.argv[1], "c*_t*_s*"))):
    if not os.path.isdir(d):
        continue
    m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
    z = np.load(os.path.join(d, "timeseries.npz"))
    x = z["px"] - z["px"][0]
    pre = (x >= 17) & (x < 20)
    g[os.path.basename(d).split("_")[0]].append((m["fell"], m["self_collision"], x.max(), z["vx"][pre].mean() if pre.any() else np.nan,
                                                 z["vx"][x >= 20].mean() if (x >= 20).any() else np.nan))
for c in sorted(g, key=lambda k: float(k[1:])):
    r = g[c]
    print(f"pfs cmd {c[1:]}: survived {sum(not f for f, *_ in r)}/{len(r)}  self {sum(s for _, s, *_ in r)}  dist mean "
          f"{np.mean([d for *_, d, _, _ in r]):.1f} m  entry {np.nanmean([e for *_, e, _ in r]):.2f}  rough v {np.nanmean([v for *_, v in r]):.2f}")
EOF
