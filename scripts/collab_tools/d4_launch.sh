#!/usr/bin/env bash
# Local: start the Objective D 15-update trial on Mars (training && screen in tmux claude_d4), wait, fetch results.
# Usage: d4_launch.sh [wait]
cd "D:/inter iit/collab/tools"
if [ "${1:-}" != wait ]; then
  bash push_tools.sh patch_objd1.py d4_go.sh d4_watch.sh d1_meas.py d2_delay.py d3_sweep.py posture_audit.py || exit 1
  bash mars_cmd.sh 'bash claude_stab/tools/d4_go.sh' 2>&1 | grep -v "already patched" > d4_launch.txt
  cat d4_launch.txt
  grep -q "^Started d1a" d4_launch.txt || exit 1
fi
for i in $(seq 1 240); do
  bash mars_cmd.sh 'tmux has-session -t =claude_d4 2>/dev/null' || break
  [ $((i % 8)) -eq 0 ] && bash mars_cmd.sh 'cd claude_stab; grep -a "^d1a exit" d1a.log; grep -a "^===" speed/d4_d1a.txt 2>/dev/null | tail -1'
  sleep 30
done
bash mars_cmd.sh 'cd claude_stab; grep -a "TurnBCPPO\|^d1a exit\|Traceback\|restored terrain" d1a.log | cut -c1-260 | head -8; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d1a | tail -1); ~/venvs/dhav/bin/python tools/c1_tb_series.py $R Loss/w2a_beta Loss/w2a_teacher_env_frac Loss/d_turn_frac Loss/d_teacher_gap_turn Loss/d_bc_prot Loss/d_bc_turn Loss/d_abs_prot_legs Loss/d_abs_sprint_legs Loss/d_abs_sprint_wheels Loss/d_abs_turn_legs Loss/d_abs_turn_wheels Loss/d_self_jit_parity 2>&1 | cut -c1-260' > d4_train.txt 2>&1
bash mars_cmd.sh 'cat claude_stab/speed/d4_d1a.txt' > d4_results.txt 2>&1
cat d4_train.txt; grep -c . d4_results.txt; grep -a "D4_WATCH\|FAILED\|Traceback" d4_results.txt | head
