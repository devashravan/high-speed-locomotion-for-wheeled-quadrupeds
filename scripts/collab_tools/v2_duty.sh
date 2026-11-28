#!/usr/bin/env bash
# Local (28 Nov): motor-limit shares of e6 @2000 and d2g @1528 over the judges' battery (pushes, 30 ms delay, blocks,
# payload; noise seed 0) + cost of transport per group.   v2_duty.sh start | status | fetch
# start: pushes the tools and starts tmux claude_v2 on Mars; fetch: copies speed/v2_duty.txt and the per-run detail.
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
case "${1:-status}" in
  start)
    python -m py_compile patch_duty.py duty_table.py || { echo "SYNTAX ERROR"; exit 1; }
    scp -q $K patch_duty.py duty_table.py mars@10.61.0.192:claude_stab/tools/ || exit 1
    scp -q $K mars_v2_duty.sh mars@10.61.0.192:claude_stab/tools/v2_duty.sh || exit 1
    bash mars_cmd.sh 'cd claude_stab; tmux has-session -t =claude_v2 2>/dev/null && { echo "claude_v2 already running"; exit 1; }; pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null && { echo "evaluators running"; exit 1; }; tmux new-session -d -s claude_v2 "bash tools/v2_duty.sh e6_2000=$PWD/ckpt/pkg_e6_2000_c70/model_jit.pt d2g_1528=$PWD/ckpt/pkg_2026-11-28_01-35-09_d2g_1528_c70/model_jit.pt"; sleep 20; cat speed/v2_duty.txt; echo "evaluators: $(pgrep -fc "eval_scenario_dhav1w[.]py")"'
    ;;
  status)
    bash mars_cmd.sh 'cd claude_stab; date +%H:%M; tmux has-session -t =claude_v2 2>/dev/null && echo running || echo "not running"; tail -4 speed/v2_duty.txt; for d in speed/deva_sweep/v2_*; do echo "$d: $(find $d -name metrics.json | wc -l) of 114"; done; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
    ;;
  fetch)
    bash mars_cmd.sh 'cd claude_stab; cat speed/v2_duty.txt' > v2_duty.txt 2>&1
    for L in e6_2000 d2g_1528; do bash mars_cmd.sh "cat claude_stab/speed/deva_sweep/v2_${L}_nz0_measured/duty_runs.txt" > v2_duty_runs_$L.txt 2>&1; done
    cat v2_duty.txt
    ;;
esac
