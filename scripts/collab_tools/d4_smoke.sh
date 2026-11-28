#!/usr/bin/env bash
# Local: push the Objective D trial files to Mars, run the 256-env / 3-update smoke, wait, fetch the key log lines.
cd "D:/inter iit/collab/tools"
bash push_tools.sh patch_objd1.py d4_go.sh d4_watch.sh d1_meas.py d2_delay.py d3_sweep.py || exit 1
bash mars_cmd.sh 'rm -rf claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d1smoke; bash claude_stab/tools/d4_go.sh smoke' 2>&1 | grep -v "already patched" > d4_smoke.txt
tail -3 d4_smoke.txt
for i in $(seq 1 60); do
  bash mars_cmd.sh 'tmux has-session -t =claude_d4 2>/dev/null' || break
  sleep 15
done
bash mars_cmd.sh 'cd claude_stab; grep -a "TurnBCPPO\|d1smoke exit\|Traceback\|Error\|assert\|restored terrain\|terrain grid" d1smoke.log | cut -c1-300 | head -20; echo ---; grep -a " d_\|w2a_" d1smoke.log | cut -c1-120 | tail -44; echo ---; awk "/Learning iteration/{buf=\"\"} {buf=buf \"\n\" \$0} END{print buf}" d1smoke.log | grep -a "arm10_episodes/episodes/\|arm10_episodes/falls/\|twist/" | cut -c1-100 | head -40; rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d1smoke; df -h / | tail -1' >> d4_smoke.txt 2>&1
grep -c . d4_smoke.txt
