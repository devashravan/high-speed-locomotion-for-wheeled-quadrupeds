#!/usr/bin/env bash
# Local, CPU, NO training (speed plan, thigh track, 29 Nov): what does the hand-built held gait do with its thigh?
# Signed thigh / knee power with the wheel on the ground and in the air, on the motor law the gait was tuned on
# (linear; on today's measured curve it falls after 1.4-2.1 s).   -> tools/hold_power.txt
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/analysis/speed_limit" || exit 1
O="D:/inter iit/collab/tools/hold_power.txt"; : > "$O"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
S=handoff/trot_6p5_T0p20_no_overlap.npz
for G in hold_c_mid hold_c; do
  echo "######## gains $G, law linear" >> "$O"
  XT_HA_LAW=linear "$PY" hold_audit.py run --seed $S --gains results/$G.json --seconds 12 2>&1 | grep -v "^\s*$" | tail -30 >> "$O"
done
grep -a "########\|== AUDIT\|trunk speed\|POWER\|wheel on\|wheel in\|thigh\|knee \|whole cycle\|Traceback\|Error" "$O" | cut -c1-230
echo HOLD_POWER_DONE
