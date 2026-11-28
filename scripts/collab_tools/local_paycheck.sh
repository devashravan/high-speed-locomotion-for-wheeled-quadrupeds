#!/usr/bin/env bash
# Laptop (CPU, ONE evaluator process at a time): does a checkpoint roll over with 10 kg shifted sideways when
# nobody steers? The PS-suite cases that separate Stab2-250 (curves off the line, stays up) from the measured-law
# control at label 150 (rolls over): measured leg law, command 6.0, 100 m, --heading-hold off, 10 kg at whole-robot
# COM shift (0, +7, +14) cm and (+7, +7, +14) cm; plus the same two with the team sweep's line hold.
# Usage: local_paycheck.sh <label> <policy_jit.pt> [<label> <policy_jit.pt> ...]
# Out: D:/inter iit/collab/speed/loc/pc_<label>_<case>/ ; one line per run.
set -u
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
EV="/d/inter iit/rith-run-readonly"; S="/d/inter iit/collab/speed/loc"; mkdir -p "$S"
while [ $# -ge 2 ]; do
  L="$1"; J="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2
  for spec in "y7_nohold|0 0.07 0.14|off" "c77_nohold|0.07 0.07 0.14|off" "y7_line|0 0.07 0.14|line" "c77_line|0.07 0.07 0.14|line"; do
    n="${spec%%|*}"; r="${spec#*|}"; xyz="${r%%|*}"; hold="${r#*|}"
    out="$S/pc_${L}_$n"; rm -rf "$out" "$out.log"
    # shellcheck disable=SC2086
    ( cd "$EV" && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 "$PY" \
        scripts/eval_scenario_dhav1w.py --policy "$J" --name p --out "$out" --seed 0 --cmd-vel 6.0 0 0 --distance 100 \
        --heading-hold $hold --leg-curve measured --payload-kg 10 --com-shift $xyz --no-plot --no-timeseries > "$out.log" 2>&1 )
    "$PY" - "$out" "$L $n" <<'PYEOF'
import json, sys
try:
    m = json.load(open(sys.argv[1] + "/metrics.json"))["metrics"]
    print(f"{sys.argv[2]:28s} fell {str(m.get('fell')):5s} cause {str(m.get('fall_cause')):12s} at {m.get('fall_distance_m') or 0:5.1f} m  "
          f"finished {str(m.get('completed')):5s} time {m.get('run_time_s') or 0:6.2f}  held {m.get('vx_held') or 0:5.2f}  "
          f"lateral peak {m.get('lateral_peak_m', float('nan')):+6.1f} m  self {m.get('self_collision_s', 0):.3f} s")
except Exception as e:
    print(f"{sys.argv[2]:28s} n/a ({type(e).__name__})")
PYEOF
  done
done
