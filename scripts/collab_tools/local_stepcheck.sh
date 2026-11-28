#!/usr/bin/env bash
# Laptop (CPU, ONE evaluator process at a time): the two things the measured-law fine-tune changes, per policy:
#   flat  : standing 100 m at command 6.0 (the sprint)
#   step  : the sweep's E/step_10cm (100 m, 10 cm steps, line hold) -> smallest gap between robot parts
# Measured leg law, seed 0. One tools/clearance_table.py line per run.
# Usage: local_stepcheck.sh <label> <policy_jit.pt> [<label> <policy_jit.pt> ...]
set -u
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
EV="/d/inter iit/rith-run-readonly"; S="/d/inter iit/collab/speed/loc"; T="/d/inter iit/collab/tools"; mkdir -p "$S"
while [ $# -ge 2 ]; do
  L="$1"; J="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2
  for spec in "flat|--heading-hold off" "step|--heading-hold line --terrain step --terrain-height 0.10"; do
    n="${spec%%|*}"; a="${spec#*|}"
    out="$S/sc_${L}_$n"; rm -rf "$out" "$out.log"
    # shellcheck disable=SC2086
    ( cd "$EV" && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 "$PY" \
        scripts/eval_scenario_dhav1w.py --policy "$J" --name s --out "$out" --seed 0 --cmd-vel 6.0 0 0 --distance 100 \
        --leg-curve measured --no-plot --no-timeseries $a > "$out.log" 2>&1 )
    "$PY" "$T/clearance_table.py" "$out"
  done
done
