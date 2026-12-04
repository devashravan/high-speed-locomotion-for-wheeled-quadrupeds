#!/usr/bin/env bash
# Local (laptop, CPU): the model card's command sweep with the STOCK evaluator of the own-fast branch
# (scripts/eval_policy_dhav1w.py as shipped: its own motor model), on "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/m36b_6997/model_6997_jit.pt". One process.
# Output: collab/tools/card_m36b/{flat...}/runs.csv ; log collab/tools/card_m36b.log
W="/d/inter iit/own-fast"; T="/d/inter iit/collab/tools"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
cd "$W" || exit 1
rm -rf "$T/card_m36b"; mkdir -p "$T/card_m36b"
CUDA_VISIBLE_DEVICES=-1 "$PY" -W ignore scripts/eval_policy_dhav1w.py --policy "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/m36b_6997/model_6997_jit.pt" --terrain flat \
  --axes forward lateral yaw --vx -1.0 -0.5 0.0 0.5 1.0 2.0 3.0 4.0 5.0 6.0 7.0 --vy -1.0 -0.5 0.5 1.0 --wz -1.0 -0.5 0.5 1.0 \
  --duration 8 --transient 2.5 --out "$T/card_m36b" > "$T/card_m36b.log" 2>&1
echo "exit $?" >> "$T/card_m36b.log"
tail -4 "$T/card_m36b.log" | cut -c1-200
F=$(find "$T/card_m36b" -name runs.csv | head -1)
[ -n "$F" ] && "$PY" -c "
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    print(f\"{r['axis']:8s} cmd {float(r['cmd_vx']):+5.2f} {float(r['cmd_vy']):+5.2f} {float(r['cmd_wz']):+5.2f} | vx {float(r['vx_mean']):+6.3f} vy {float(r['vy_mean']):+6.3f} wz {float(r['yaw_mean']):+6.3f} | h {float(r['height_mean']):.3f} | cot {r['cot'][:5]} | alive {r['alive_frac']} fell {r['fell']}\")
" "$F"
echo CARD_LOCAL_DONE
