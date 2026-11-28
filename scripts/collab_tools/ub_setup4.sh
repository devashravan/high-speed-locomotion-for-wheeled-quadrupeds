#!/usr/bin/env bash
# New machine step 5: wait for the environment build, push the adapted tools, run the verification.
cd "D:/inter iit/collab/tools"
for i in $(seq 1 60); do
  bash ub_cmd.sh 'grep -q "ENV_DONE\|ENV_FAIL" env_build.log' && break; sleep 20
done
bash ub_cmd.sh 'tail -8 env_build.log'
bash ub_cmd.sh 'grep -q ENV_DONE env_build.log' || exit 1
bash ub_push.sh b1_run.sh c1_go.sh pick_gpu.sh ub_verify.sh > /dev/null
bash ub_cmd.sh 'tmux new -d -s verify "bash $HOME/claude_stab/tools/ub_verify.sh"; for i in $(seq 1 80); do grep -q VERIFY_DONE claude_stab/speed/verify.txt 2>/dev/null && break; tmux has-session -t =verify 2>/dev/null || break; sleep 10; done; cat claude_stab/speed/verify.txt'
