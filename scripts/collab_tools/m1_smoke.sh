#!/usr/bin/env bash
# Local: push the Plan M files to Mars, run the 256-env / 3-update smoke, wait for it, fetch the log's key lines.
cd "D:/inter iit/collab/tools"
bash push_tools.sh patch_objm1.py m1_go.sh m1_watch.sh m1_peak.py || exit 1
bash mars_cmd.sh 'bash claude_stab/tools/m1_go.sh smoke' > m1_smoke.txt 2>&1
tail -4 m1_smoke.txt
for i in $(seq 1 60); do
  bash mars_cmd.sh 'tmux has-session -t =claude_m1 2>/dev/null' || break
  sleep 15
done
bash mars_cmd.sh 'cd claude_stab; grep -a "MergeBCPPO\|m1smoke exit\|Traceback\|Error\|assert\|terrain counts" m1smoke.log | cut -c1-300 | head -30; echo ---; grep -a "m_\|w2a_\|c1_bars_case\|Mean episode length\|Mean reward\|c1_load\|m_loaded" m1smoke.log | cut -c1-160 | tail -70; echo ---; tail -25 m1smoke.log | cut -c1-200; df -h / | tail -1' >> m1_smoke.txt 2>&1
grep -c . m1_smoke.txt
