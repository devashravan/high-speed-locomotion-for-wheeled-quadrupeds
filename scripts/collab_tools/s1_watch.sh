#!/usr/bin/env bash
# Laptop CPU: S1 speed screen gate (ChatGPT round 3). For every saved S1 label: standing 100 m at commands 6.5 and 7.0, measured
# law, heading hold, seed 0 (flat runs are deterministic), packaged with Stab2-250's params; peak / best 1 s / cruise 50-100 m.
# Pass = cruise >= 6.35 at either command on two consecutive labels, clean. Log: collab/runs/s1_gate.txt (+ copy in live/gates).
set -u
C="/d/inter iit/collab"; OF="/d/inter iit/own-fast"; LOG="$C/runs/s1_gate.txt"; touch "$LOG"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
PARAMS="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/stab2_250_cap6/params"
RITH="/d/inter iit/rith-run-readonly"
for N in 50 100 150 200 250 299; do
  while true; do
    R=$(ls -d "$OF"/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_s1 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    grep -q "s1 exit" "$C/runs/s1.log" 2>/dev/null && { echo "S1_DONE (no label $N)" >> "$LOG"; exit 0; }
    sleep 30
  done
  sleep 5
  P="$C/ckpt/s1_$N"; rm -rf "$P"; mkdir -p "$P"; cp "$R/model_${N}_jit.pt" "$P/"; cp -r "$PARAMS" "$P/"
  O="$C/runs/s1_eval/$N"; rm -rf "$O"; mkdir -p "$O"
  for c in 6.5 7.0; do
    ( cd "$RITH" && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$RITH" OMP_NUM_THREADS=1 PYTHONUTF8=1 "$PY" scripts/eval_scenario_dhav1w.py \
        --policy "$P/model_${N}_jit.pt" --name d --out "$O/s1_${N}_${c/./}" --cmd-vel $c 0 0 --distance 100 --seed 0 \
        --heading-hold heading --leg-curve measured --no-plot > "$O/${c/./}.log" 2>&1 ) &
  done
  wait
  { echo "=== $(date +%H:%M) s1 label $N"; "$PY" "$C/tools/peak_table.py" "$O"; } >> "$LOG" 2>&1
  mkdir -p "$C/live/gates"; cp "$LOG" "$C/live/gates/s1_gate.txt"
done
echo S1_DONE >> "$LOG"
