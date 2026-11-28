#!/usr/bin/env bash
# Mars: Codex r25 acceptance numbers for one checkpoint: 10 kg on top, whole COM (0, +-7, +14) and centred,
# cmd (6, 0, 0), 12 s; mean wz and vx over seconds 4-12 after the command. Usage: yaw_check.sh <jit> <out>
set -u
P="$1"; O="$2"; mkdir -p "$O"
cd "$HOME/claude_stab/rith"
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1
PY="$HOME/venvs/dhav/bin/python"
for c in "0 0.07 0.14:yp" "0 -0.07 0.14:ym" "0 0 0.14:c0"; do
  s=${c%%:*}; n=${c##*:}
  "$PY" scripts/eval_scenario_dhav1w.py --policy "$P" --name "$n" --out "$O/$n" --cmd-vel 6.0 0 0 --duration 12 \
      --seed 0 --heading-hold off --leg-curve linear --no-plot --payload-kg 10 --com-shift $s > "$O/$n.log" 2>&1 &
done
wait
"$PY" - "$O" <<'EOF'
import os, sys
import numpy as np
for n in ("yp", "ym", "c0"):
    f = os.path.join(sys.argv[1], n, "timeseries.npz")
    if not os.path.isfile(f):
        print(n, "NO RESULT"); continue
    z = np.load(f); t = z["t"]; on = z["cmd_vx"] > 0.1; m = on & (t >= t[on][0] + 4)
    if not m.any():
        print(f"{n}: ended at {t[-1]:.1f} s (fell?)"); continue
    print(f"{n}: wz {z['wz'][m].mean():+.3f}  vx {z['vx'][m].mean():.2f}  roll {np.degrees(z['roll'][m]).mean():+.1f}  "
          f"lat_end {z['py'][-1] - z['py'][0]:+.1f} m")
EOF
