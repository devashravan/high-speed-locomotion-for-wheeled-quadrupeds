#!/usr/bin/env bash
# watch_eval.sh <run_name_suffix> [cmd] : while a run trains, speed-check every new model_N_jit.pt (CPU,
# 2 evaluator processes: linear + measured leg law, standing 100 m, flat, seed 0, cmd default 7.0).
# One line per checkpoint in collab/speed/watch_<suffix>.txt. Stops when collab/runs/STOP_WATCH_<suffix> exists.
set -u
S="$1"; V="${2:-7.0}"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
OUT="/d/inter iit/collab/speed/watch_$S"; mkdir -p "$OUT"; SUM="/d/inter iit/collab/speed/watch_$S.txt"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while [ ! -f "/d/inter iit/collab/runs/STOP_WATCH_$S" ]; do
  RD=$(ls -d "/d/inter iit/own-fast/logs/him_rsl_rl/mjlab/dhav1w/highspeed/"*_"$S" 2>/dev/null | tail -1)
  [ -z "$RD" ] && { sleep 30; continue; }
  for J in "$RD"/model_*_jit.pt; do
    [ -f "$J" ] || continue
    N=$(basename "$J" _jit.pt)
    [ -f "$OUT/$N.done" ] && continue
    # the jit is written right after the .pt; give it a moment to finish
    sleep 20
    ( cd "/d/inter iit/rith-run-readonly"; export PYTHONPATH="$PWD"
      for L in linear measured; do
        "$PY" scripts/eval_scenario_dhav1w.py --policy "$J" --name speed --out "$OUT/${N}_$L" --cmd-vel $V 0 0 --distance 100 --seed 0 --heading-hold off --leg-curve $L > "$OUT/${N}_$L.log" 2>&1 &
      done; wait )
    "$PY" - "$OUT" "$N" >> "$SUM" <<'PYEOF'
import json, os, sys
o, n = sys.argv[1], sys.argv[2]
parts = []
for L in ("linear", "measured"):
    f = os.path.join(o, f"{n}_{L}", "metrics.json")
    if not os.path.isfile(f):
        parts.append(f"{L} NO RESULT"); continue
    m = json.load(open(f))["metrics"]
    parts.append(f"{L} held {m['vx_held']:5.2f} 100m {m['run_time_s']:6.2f}s fell {m['fell']} self {m['self_collision']} body {m.get('body_contact')}")
print(f"{n:11s} " + " | ".join(parts), flush=True)
PYEOF
    touch "$OUT/$N.done"
  done
  sleep 30
done
