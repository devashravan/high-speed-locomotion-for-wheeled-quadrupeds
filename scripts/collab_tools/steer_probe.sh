#!/usr/bin/env bash
# Mars: steering-authority probe (Codex r24). 10 kg on top, whole COM (0, +-7, +14) cm and centred, cmd vx 6.0 / 3.0,
# wz 0 / +0.3 / -0.3, 12 s; prints mean wz, vx, vy over seconds 4-12 after the command.
# Usage: steer_probe.sh <policy_jit.pt> <out_dir> [jobs=14]
set -u
P="$1"; O="$2"; J="${3:-14}"; mkdir -p "$O"
cd "$HOME/claude_stab/rith"
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1
PY="$HOME/venvs/dhav/bin/python"
for v in 6.0 3.0; do for c in "0 0.07 0.14:yp" "0 -0.07 0.14:ym" "0 0 0.14:c0"; do for w in 0 0.3 -0.3; do
  s=${c%%:*}; n="v${v}_${c##*:}_w${w}"
  while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do wait -n; done
  [ -f "$O/$n/timeseries.npz" ] || "$PY" scripts/eval_scenario_dhav1w.py --policy "$P" --name "$n" --out "$O/$n" \
      --cmd-vel "$v" 0 "$w" --duration 12 --seed 0 --heading-hold off --leg-curve linear --no-plot \
      --payload-kg 10 --com-shift $s > "$O/$n.log" 2>&1 &
done; done; done
wait
"$PY" - "$O" <<'EOF'
import glob, os, sys
import numpy as np
rows = []
for d in sorted(glob.glob(os.path.join(sys.argv[1], "v*"))):
    f = os.path.join(d, "timeseries.npz")
    if not os.path.isfile(f):
        continue
    z = np.load(f); t = z["t"]; on = np.abs(z["cmd_vx"]) > 0.1
    if not on.any():
        continue
    m = on & (t >= t[on][0] + 4)
    if not m.any():
        print(f"{os.path.basename(d):18s} ended early (t={t[-1]:.1f})"); continue
    print(f"{os.path.basename(d):18s} wz {z['wz'][m].mean():+6.3f} (cmd {z['cmd_wz'][m].mean():+.2f})  "
          f"vx {z['vx'][m].mean():5.2f}  vy {z['vy'][m].mean():+5.2f}  roll {np.degrees(z['roll'][m]).mean():+5.1f}")
EOF
