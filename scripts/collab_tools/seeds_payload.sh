#!/usr/bin/env bash
# seeds_hard.sh <name> <jit> : the battery's two weak spots as multi-seed proxies (teammate A's evaluator, linear law,
# SEQUENTIAL because terrain scenes are written to a shared file):
#   steps: 40 m run-up + blocks 10 cm, cmd 6.0, 60 m, seeds 0-4
#   payload: 10 kg, whole-robot COM +0.07 x, uneven 10 cm after 20 m, cmd 3.6, 60 m, seeds 0-4
set -u
N="$1"; P="$2"; O="/d/inter iit/collab/speed/seeds_$N"; mkdir -p "$O"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
cd "/d/inter iit/rith-run-readonly"; export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1
for S in 0 1 2 3 4; do [ -n "${ONLY_PAYLOAD:-}" ] && { "$PY" scripts/eval_scenario_dhav1w.py --policy "$P" --name payload --out "$O/payload_s$S" --cmd-vel 3.6 0 0 --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 --payload-kg 10 --com-shift 0.07 0 0 --seed $S --heading-hold off --leg-curve linear --no-plot > "$O/payload_s$S.log" 2>&1; continue; }
  "$PY" scripts/eval_scenario_dhav1w.py --policy "$P" --name steps --out "$O/steps_s$S" --cmd-vel 6.0 0 0 --distance 60 --runup 40 --terrain blocks --terrain-height 0.10 --seed $S --heading-hold off --leg-curve linear --no-plot > "$O/steps_s$S.log" 2>&1
  "$PY" scripts/eval_scenario_dhav1w.py --policy "$P" --name payload --out "$O/payload_s$S" --cmd-vel 3.6 0 0 --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 --payload-kg 10 --com-shift 0.07 0 0 --seed $S --heading-hold off --leg-curve linear --no-plot > "$O/payload_s$S.log" 2>&1
done
"$PY" - "$O" "$N" <<'EOF'
import json, os, sys
o, n = sys.argv[1], sys.argv[2]
for kind in ("steps", "payload"):
    rows = []
    for s in range(5):
        f = os.path.join(o, f"{kind}_s{s}", "metrics.json")
        if not os.path.isfile(f): rows.append("ERR"); continue
        m = json.load(open(f))["metrics"]
        bad = [k for k in ("fell", "self_collision", "body_contact") if m.get(k)]
        rows.append("ok" if not bad and m.get("end_reason") == "distance" else "+".join(bad) or str(m.get("end_reason")))
    print(f"{n:14s} {kind:8s} clean {rows.count('ok')}/5  {rows}", flush=True)
EOF
