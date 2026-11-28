#!/usr/bin/env bash
# Local (28 Nov): motor-limit shares + wheel time above 40 rad/s + paired cost of transport of the working base
# p1 @2080 against e6 @2000 over the judges' battery, noise seeds 0 / 1 / 2 (mars_v3_duty.sh; e6's batteries are
# reused if still on Mars).   v3p.sh start | fetch    -> tools/v3p_duty.txt, tools/v3p_runs_p1_2080_nz<seed>.txt
cd "D:/inter iit/collab/tools"
case "${1:-fetch}" in
  start)
    bash mars_cmd.sh 'cd claude_stab; tmux has-session -t =claude_v3 2>/dev/null && { echo "claude_v3 already running"; exit 1; }; tmux new-session -d -s claude_v3 "bash tools/v3_duty.sh p1_2080=$PWD/ckpt/pkg_p1_2080_c70/model_jit.pt e6_2000=$PWD/ckpt/pkg_e6_2000_c70/model_jit.pt"; sleep 15; cat speed/v3_duty.txt'
    ;;
  fetch)
    for i in $(seq 1 240); do bash mars_cmd.sh 'tmux has-session -t =claude_v3 2>/dev/null' || break; sleep 15; done
    bash mars_cmd.sh 'cat claude_stab/speed/v3_duty.txt' > v3p_duty.txt 2>&1
    for n in 0 1 2; do bash mars_cmd.sh "cat claude_stab/speed/deva_sweep/v3_p1_2080_nz${n}_measured/duty_runs.txt" > v3p_runs_p1_2080_nz$n.txt 2>&1; done
    grep -a "^v3_\|^paired\|^all \|^93 \|scored runs\|^== \|FAIL\|DONE" v3p_duty.txt
    ;;
esac
