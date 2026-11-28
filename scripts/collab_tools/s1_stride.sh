#!/usr/bin/env bash
# Local (28 Nov): posture step 1, stride-phase stance of e6 @2000, d2g @1528 and a1e_919 at commands 5 and 7
# (tools/s1_stride.py via mars_s1.sh in tmux claude_s1; it waits for other evaluator batches).  -> tools/s1_stride.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
python -m py_compile s1_stride.py || { echo "SYNTAX ERROR"; exit 1; }
scp -q $K s1_stride.py mars@10.61.0.192:claude_stab/tools/ || exit 1
scp -q $K mars_s1.sh mars@10.61.0.192:claude_stab/tools/s1.sh || exit 1
bash mars_cmd.sh 'cd claude_stab; tmux has-session -t =claude_s1 2>/dev/null && { echo "claude_s1 already running"; exit 1; }; tmux new-session -d -s claude_s1 "bash tools/s1.sh"' || exit 1
sleep 30
for i in $(seq 1 240); do bash mars_cmd.sh 'tmux has-session -t =claude_s1 2>/dev/null' || break; sleep 15; done
bash mars_cmd.sh 'cat claude_stab/speed/s1_stride.txt' > s1_stride.txt 2>&1
cat s1_stride.txt
