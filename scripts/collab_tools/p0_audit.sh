#!/usr/bin/env bash
# Local: Phase 0 torque-limit audit on Mars with the team lead's eval (collab/evalhs copy; legs = the judge's Discord dyno law,
# wheels = the deploy.yaml line). One evaluator process per policy, 2 at a time, in tmux claude_hs (light enough to run
# beside training). Usage: p0_audit.sh start | status | table
cd "D:/inter iit/collab/tools"
case "${1:-status}" in
start)
  bash mars_cmd.sh 'cd claude_stab; ls evalhs/scripts/eval_policy_dhav1w.py evalhs/run_hs.sh evalhs/over95_table.py >/dev/null || { echo "evalhs missing"; exit 1; }; [ "$(df -Pm / | awk "NR==2 {print \$4}")" -ge 600 ] || { echo "disk low"; exit 1; }; tmux has-session -t =claude_hs 2>/dev/null && { echo "claude_hs already running"; exit 1; }; C=$PWD/ckpt; ls -d $C/pkg_umang_a10* $C/pkg_a1e_919_c70 $C/pkg_2026-11-28_01-35-09_d2g_1528_c70 | head; ls $C/pkg_umang_a10*/ | head -5; rm -rf speed/hs_measured/p0_*; tmux new-session -d -s claude_hs -c $PWD "(bash evalhs/run_hs.sh p0_d2g_1528 $C/pkg_2026-11-28_01-35-09_d2g_1528_c70/model_jit.pt 2.0 3.0 4.0 5.0 6.0 7.0 & bash evalhs/run_hs.sh p0_a10_200 \$(ls $C/pkg_umang_a10*/model*jit*.pt | head -1) 2.0 3.0 4.0 5.0 5.8 & wait; bash evalhs/run_hs.sh p0_a1e_919 $C/pkg_a1e_919_c70/model_jit.pt 5.0 6.0 7.0; echo P0_DONE > speed/hs_measured/p0_done.txt)"; echo started' ;;
status)
  bash mars_cmd.sh 'cd claude_stab/speed/hs_measured; tail -n 2 p0_*.log 2>/dev/null | cut -c1-160; ls p0_done.txt 2>/dev/null; find . -path "./p0_*" -name "*.png" | wc -l' ;;
table)
  bash mars_cmd.sh 'cd claude_stab; ~/venvs/dhav/bin/python evalhs/over95_table.py speed/hs_measured p0_d2g_1528 p0_a10_200 p0_a1e_919' > p0_over95.txt 2>&1
  grep -c . p0_over95.txt ;;
esac
