#!/usr/bin/env bash
# Local: start an Objective D2 run on Mars (training && 12-seed dashes of every checkpoint, tmux claude_d5), wait, fetch
# the training series and the dash table. Usage: d5_launch.sh <run> [wait]     (run name, e.g. d2a)
cd "D:/inter iit/collab/tools"
RN=${1:?run name}
if [ "${2:-}" != wait ]; then
  bash push_tools.sh patch_objd2.py patch_objd2_alg.txt d5_go.sh d5_watch.sh d1_meas.py d2_delay.py d3_sweep.py posture_audit.py d5_series.py || exit 1
  # every XT_D2_* variable of this (local) shell is passed on to the launcher on Mars
  PASS=$(env | grep "^XT_D2_" | grep -v "^XT_D2_RUN=" | tr "\n" " ")
  bash mars_cmd.sh "XT_D2_RUN=$RN $PASS bash claude_stab/tools/d5_go.sh" 2>&1 | grep -v "already patched" > d5_launch_$RN.txt
  cat d5_launch_$RN.txt
  grep -q "^Started $RN" d5_launch_$RN.txt || exit 1
fi
for i in $(seq 1 240); do
  bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break
  [ $((i % 8)) -eq 0 ] && bash mars_cmd.sh "cd claude_stab; grep -ac 'Learning iteration' $RN.log; grep -a '^$RN exit' $RN.log"
  sleep 30
done
bash mars_cmd.sh "cd claude_stab; grep -a 'TrackBCPPO\|^$RN exit\|Traceback\|restored terrain' $RN.log | cut -c1-260 | head -8; ~/venvs/dhav/bin/python tools/d5_series.py $RN.log" > d5_train_$RN.txt 2>&1
bash mars_cmd.sh "cat claude_stab/speed/d5_${RN}_dash.txt" > d5_dash_$RN.txt 2>&1
grep -c . d5_train_$RN.txt d5_dash_$RN.txt; grep -a "D5_WATCH\|FAILED\|Traceback" d5_dash_$RN.txt | head
