#!/usr/bin/env bash
# 1 Dec ~14:10: smoke 3 of L1 (GPT 202 fixes: 0-1 s stand, line hold on every L dash, failure charge); if clean, the real
# run m15l (team lead: "start the run when confirmed everything"), then chain151 (checkpoint checks).
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
bash mars_l1.sh smoke | tail -2 || exit 1
for i in $(seq 1 120); do mc "grep -qa PAYLOAD_DONE claude_stab/payload_l1.log" && break; sleep 20; done
mc "cat claude_stab/payload_l1.log" > payload_l1_smoke3.log
grep -a "l1smoke exit\|Traceback\|Error" payload_l1_smoke3.log | head -5
OK=1
grep -qa "l1smoke exit 0" payload_l1_smoke3.log || OK=0
grep -qa "Traceback" payload_l1_smoke3.log && OK=0
D=$(grep -a "l1_stats/win_dist_flat" payload_l1_smoke3.log | tail -1 | awk '{print $NF}')
echo "win_dist_flat $D"
python -c "import sys; d=float('${D:-nan}'); sys.exit(0 if 4.0 < d < 15.0 else 1)" || OK=0
if [ $OK != 1 ]; then echo "SMOKE3_NOT_CLEAN - run NOT started"; exit 1; fi
sleep 5
bash mars_l1.sh go | tail -3
bash chain151.sh
