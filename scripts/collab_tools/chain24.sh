#!/usr/bin/env bash
# Local chain (29 Nov, stage 3 run s3a, second screen; NO training). First screen (s3a_screen.txt): checkpoints
# 2210 / 2230 / 2250 / 2269 reach 6.09-6.105 / 6.18-6.22 but the 30 ms wheel distance is 202-208 mm (floor 212.4) and
# pitch -2.2 / -2.3 (limit 2.1). Where along the run was the delayed distance lost? The teacher ramps in over the first
# 30 actor updates (2170 -> 2200): screen 2180 / 2190 / 2200 / 2220.   -> tools/s3a_screen2.txt
cd "D:/inter iit/collab/tools"
RN=s3a; CK="2180 2190 2200 2220"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
bash ub_s3_fetch.sh $RN $CK | tail -2 || exit 1
sleep 60; waitfree
cp es_$RN.txt es_${RN}_first.txt; cp es_${RN}_over95.txt es_${RN}_over95_first.txt
XT_JOBS=13 bash e_screen.sh $RN $CK > /dev/null 2>&1
cat es_$RN.txt es_${RN}_over95.txt > ${RN}_screen2_raw.txt 2>/dev/null
python ps_table.py ${RN}_screen2_raw.txt | tee ${RN}_screen2.txt
grep -a "disk low\|not exported\|Traceback" es_$RN.txt | head -3
echo CHAIN24_DONE
