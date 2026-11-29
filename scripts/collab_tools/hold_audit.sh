#!/usr/bin/env bash
# Local, CPU, NO training (speed plan stage 2): audit the hand-built held gait under today's rules.
# The two saved gaits (seed handoff/trot_6p5_T0p20_no_overlap.npz): results/hold_c_mid.json = "robust 6.45 m/s",
# results/hold_c.json = "nominal 6.81 m/s"; each with the motor law it was tuned on (linear) and with today's
# measured leg curve.   -> tools/hold_audit.txt
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/analysis/speed_limit" || exit 1
O="D:/inter iit/collab/tools/hold_audit.txt"; : > "$O"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
"$PY" -c "import mujoco, yaml, numpy; print('mujoco', mujoco.__version__)" >> "$O" 2>&1 || { echo "the project venv lacks mujoco / yaml"; cat "$O"; exit 1; }
S=handoff/trot_6p5_T0p20_no_overlap.npz
for G in hold_c_mid hold_c; do for L in linear measured; do
  echo "######## gains $G, law $L" >> "$O"
  XT_HA_LAW=$L "$PY" hold_audit.py run --seed $S --gains results/$G.json --seconds 12 2>&1 | grep -v "^\s*$" | tail -22 >> "$O"
done; done
grep -a "########\|== AUDIT\|trunk speed\|top speed\|above 40\|requested\|closest\|fall\|fell\|forbidden\|Traceback\|Error" "$O" | cut -c1-190
echo HOLD_AUDIT_DONE
