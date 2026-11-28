#!/usr/bin/env bash
# New machine step 3: push the package list + build script, start the environment build in the folder's own tmux,
# and list what Mars has at the top level (to choose what to copy).
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
grep -v "^-e " mars_freeze.txt > req_mars.txt; wc -l req_mars.txt
scp -q $K req_mars.txt ub_env_build.sh narmety_vamshi@10.13.1.162:soumil_claude/ || exit 1
bash ub_cmd.sh 'tmux has-session -t =envbuild 2>/dev/null && echo "build already running" || tmux new -d -s envbuild "bash $HOME/ub_env_build.sh"; sleep 5; tmux ls; cat env_build.log'
echo "######## Mars top level"
bash mars_cmd.sh 'cd claude_stab; du -sh --exclude="*.log" */ .[!.]* 2>/dev/null | sort -h | tail -25; ls *.log | wc -l; du -ch *.log | tail -1; ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c1p1 logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_a1e; ls ckpt | wc -l'
