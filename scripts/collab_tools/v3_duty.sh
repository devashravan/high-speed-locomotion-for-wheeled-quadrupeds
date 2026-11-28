#!/usr/bin/env bash
# Local (28 Nov): motor-limit shares + wheel time above 40 rad/s + paired cost of transport of e6 @2000 and d2g @1528
# over the judges' battery, noise seeds 0 / 1 / 2 (mars_v3_duty.sh).   v3_duty.sh start | status | fetch
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
case "${1:-status}" in
  start)
    python -m py_compile patch_duty.py patch_duty2.py duty_table.py cot_pair.py || { echo "SYNTAX ERROR"; exit 1; }
    scp -q $K patch_duty.py patch_duty2.py duty_table.py cot_pair.py mars@10.61.0.192:claude_stab/tools/ || exit 1
    scp -q $K mars_v3_duty.sh mars@10.61.0.192:claude_stab/tools/v3_duty.sh || exit 1
    bash mars_cmd.sh 'cd claude_stab; tmux has-session -t =claude_v3 2>/dev/null && { echo "claude_v3 already running"; exit 1; }; pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null && { echo "evaluators running"; exit 1; }; tmux new-session -d -s claude_v3 "bash tools/v3_duty.sh e6_2000=$PWD/ckpt/pkg_e6_2000_c70/model_jit.pt d2g_1528=$PWD/ckpt/pkg_2026-11-28_01-35-09_d2g_1528_c70/model_jit.pt"; sleep 25; cat speed/v3_duty.txt; echo "evaluators: $(pgrep -fc "eval_scenario_dhav1w[.]py")"'
    ;;
  status)
    bash mars_cmd.sh 'cd claude_stab; date +%H:%M; tmux has-session -t =claude_v3 2>/dev/null && echo running || echo "not running"; grep -a "^===\|FAIL\|DONE" speed/v3_duty.txt | tail -4; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
    ;;
  fetch)
    bash mars_cmd.sh 'cd claude_stab; cat speed/v3_duty.txt' > v3_duty.txt 2>&1
    for L in e6_2000 d2g_1528; do for n in 0 1 2; do bash mars_cmd.sh "cat claude_stab/speed/deva_sweep/v3_${L}_nz${n}_measured/duty_runs.txt" > v3_duty_runs_${L}_nz$n.txt 2>&1; done; done
    grep -ac . v3_duty.txt; tail -2 v3_duty.txt
    ;;
esac
