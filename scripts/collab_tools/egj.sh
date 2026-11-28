#!/usr/bin/env bash
# Local (28 Nov): obstacle group on six noise seeds for trained packages (mars_egj.sh).
# Usage: egj.sh <batch> <label>=<package dir name> [...]   -> tools/egj_<batch>.txt
cd "D:/inter iit/collab/tools"
B=${1:?batch}; shift; [ $# -ge 1 ] || { echo "no packages"; exit 1; }
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
bash mars_cmd.sh "cd claude_stab; tmux has-session -t =claude_eg 2>/dev/null && { echo 'claude_eg already running'; exit 1; }; tmux new-session -d -s claude_eg \"bash tools/egj.sh $B $*\"" || exit 1
sleep 45
for i in $(seq 1 240); do bash mars_cmd.sh 'tmux has-session -t =claude_eg 2>/dev/null' || break; sleep 15; done
bash mars_cmd.sh "cat claude_stab/speed/egj_$B.txt" > egj_$B.txt 2>&1
grep -a "measured\|EGJ_" egj_$B.txt
