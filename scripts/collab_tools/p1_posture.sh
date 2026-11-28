#!/usr/bin/env bash
# Local (28 Nov): posture of e6 @2000 and d2g @1528 at commands 3 / 5 / 7, plain / 30 ms delay / 10 kg / 10 kg forward,
# plus the standing reference (mars_p1_posture.sh).   p1_posture.sh start | fetch   -> tools/p1_posture.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
case "${1:-fetch}" in
  start)
    python -m py_compile stand_ref.py || { echo "SYNTAX ERROR"; exit 1; }
    scp -q $K stand_ref.py p1_one.sh mars@10.61.0.192:claude_stab/tools/ || exit 1
    scp -q $K mars_p1_posture.sh mars@10.61.0.192:claude_stab/tools/p1_posture.sh || exit 1
    bash mars_cmd.sh 'cd claude_stab; tmux has-session -t =claude_p1 2>/dev/null && { echo "claude_p1 already running"; exit 1; }; pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null && { echo "evaluators running"; exit 1; }; tmux new-session -d -s claude_p1 "bash tools/p1_posture.sh e6_2000=$PWD/ckpt/pkg_e6_2000_c70/model_jit.pt d2g_1528=$PWD/ckpt/pkg_2026-11-28_01-35-09_d2g_1528_c70/model_jit.pt"; sleep 20; cat speed/p1_posture.txt; echo "evaluators: $(pgrep -fc "eval_scenario_dhav1w[.]py")"'
    ;;
  fetch)
    for i in $(seq 1 60); do bash mars_cmd.sh 'tmux has-session -t =claude_p1 2>/dev/null' || break; sleep 15; done
    bash mars_cmd.sh 'cat claude_stab/speed/p1_posture.txt' > p1_posture.txt 2>&1
    grep -ac . p1_posture.txt; head -6 p1_posture.txt; tail -2 p1_posture.txt
    ;;
esac
