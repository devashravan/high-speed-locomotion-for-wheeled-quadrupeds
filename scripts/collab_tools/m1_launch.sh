#!/usr/bin/env bash
# Local: push the Plan M files, start the 15-update trial on Mars (training && screen in tmux claude_m1), wait for the
# session to end, fetch the training series and the screen. Usage: m1_launch.sh [wait]   (wait = only wait + fetch)
cd "D:/inter iit/collab/tools"
if [ "${1:-}" != wait ]; then
  bash push_tools.sh patch_objm1.py m1_go.sh m1_watch.sh m1_peak.py posture_audit.py || exit 1
  bash mars_cmd.sh 'rm -rf claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m1smoke; bash claude_stab/tools/m1_go.sh' 2>&1 | grep -v "already patched" > m1_launch.txt
  cat m1_launch.txt
  grep -q "^Started m1a" m1_launch.txt || exit 1
fi
for i in $(seq 1 160); do
  bash mars_cmd.sh 'tmux has-session -t =claude_m1 2>/dev/null' || break
  [ $((i % 10)) -eq 0 ] && bash mars_cmd.sh 'cd claude_stab; grep -ac "Learning iteration" m1a.log; grep -a "m1a exit" m1a.log; ls speed/m1/*_m1a/*/*/metrics.json 2>/dev/null | wc -l'
  sleep 30
done
bash mars_cmd.sh 'cd claude_stab; grep -a "MergeBCPPO\|^m1a exit\|Traceback\|terrain" m1a.log | cut -c1-260 | head -12; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m1a | tail -1); echo "run dir $R"; ls $R | tr "\n" " "; echo; ~/venvs/dhav/bin/python tools/c1_tb_series.py $R Loss/w2a_beta Loss/w2a_teacher_env_frac Loss/m_loaded_frac Loss/m_teacher_gap_loaded Loss/m_bc_unl Loss/m_bc_load Loss/m_abs_unl_legs Loss/m_abs_unl_wheels Loss/m_abs_load_legs Loss/m_abs_load_wheels Loss/m_grad_norm arm10_episodes/loaded_episodes/eval_bars arm10_episodes/loaded_falls/eval_bars arm10_episodes/loaded_episodes/a15_uneven arm10_episodes/loaded_falls/a15_uneven arm10_episodes/loaded_episodes/flat arm10_episodes/loaded_falls/flat arm10_episodes/episodes/flat arm10_episodes/falls/flat 2>&1; cat speed/m1_m1a.txt; df -h / | tail -1' > m1_results.txt 2>&1
grep -c . m1_results.txt; grep -a "M1_WATCH\|m1a exit" m1_results.txt
