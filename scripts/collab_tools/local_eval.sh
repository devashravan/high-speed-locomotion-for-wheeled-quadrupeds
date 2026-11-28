#!/usr/bin/env bash
# Laptop (CPU): the per-checkpoint numbers of the anti-drift arms, same evaluator file and arguments as on Mars
# (tools/gait_run_eval.sh dash + tools/track_eval.sh cases), measured leg law, seed 0:
#   standing 100 m at command 6.0; speed held over seconds 4-8 at commands 3.5 / 4.5 / 6.0, unloaded and with
#   10 kg centred on top (z +0.14).  One line per policy from tools/local_table.py.
# Usage: local_eval.sh <label> <policy_jit.pt> [<label> <policy_jit.pt> ...]      LOCAL_JOBS=3 parallel runs
# Out: D:/inter iit/collab/speed/loc/<label>_*  ; lines appended to speed/loc/table.txt
set -u
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
EV="/d/inter iit/rith-run-readonly"; S="/d/inter iit/collab/speed/loc"; T="/d/inter iit/collab/tools"
JOBS=${LOCAL_JOBS:-3}
mkdir -p "$S"
ev() {  # <out dir> <policy> <evaluator args...>
  local out="$1" pol="$2"; shift 2
  rm -rf "$out" "$out.log"
  ( cd "$EV" && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 "$PY" \
      scripts/eval_scenario_dhav1w.py --policy "$pol" --name d --out "$out" --seed 0 --heading-hold off \
      --leg-curve measured --no-plot "$@" > "$out.log" 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
}
while [ $# -ge 2 ]; do
  L="$1"; J="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2
  ev "$S/${L}_dash" "$J" --cmd-vel 6.0 0 0 --distance 100
  for c in 3.5 4.5 6.0; do
    t=${c/./}
    ev "$S/${L}_u_$t" "$J" --cmd-vel $c 0 0 --duration 9
    ev "$S/${L}_p_$t" "$J" --cmd-vel $c 0 0 --duration 9 --payload-kg 10 --com-shift 0 0 0.14
  done
  wait
  "$PY" "$T/local_table.py" "$L" "$S/$L" | tee -a "$S/table.txt"
done
