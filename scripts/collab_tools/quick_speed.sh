#!/usr/bin/env bash
# Quick speed check of one exported policy (CPU): standing 100 m dash, flat, seed 0, both leg laws,
# commands 6.5 / 7.0 / 7.5. Usage: quick_speed.sh <policy_jit.pt> <out_dir>
set -u
P="$1"; O="$2"; mkdir -p "$O"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
cd "/d/inter iit/rith-run-readonly"
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for L in linear measured; do for V in 6.5 7.0 7.5; do
  "$PY" scripts/eval_scenario_dhav1w.py --policy "$P" --name speed --out "$O/${L}_v$V" --cmd-vel $V 0 0 --distance 100 --seed 0 --heading-hold off --leg-curve $L > "$O/${L}_v$V.log" 2>&1 &
done; wait; done
"$PY" - "$O" <<'PYEOF'
import json, glob, sys, os
rows = []
for d in sorted([d for d in glob.glob(os.path.join(sys.argv[1], "*_v*")) if os.path.isdir(d)]):
    f = os.path.join(d, "metrics.json")
    if not os.path.isfile(f):
        print(os.path.basename(d), "NO RESULT"); continue
    J = json.load(open(f)); m = J["metrics"]
    seg = [round(s["vx_mean"], 2) for s in J.get("segments", [])]
    print(f"{os.path.basename(d):14s} held {m['vx_held']:5.2f}  100m {m['run_time_s']:6.2f} s  avg {seg}  fell {m['fell']}  self {m['self_collision']}  body {m.get('body_contact')}")
PYEOF
