#!/usr/bin/env bash
# Relaunch after the out-of-memory kill (27 Nov 02:39): one job at a time.
#  tmux claude_a1d : the 300-update run (GPU), THEN its checkpoint watcher (10 parallel evals, every 40th update + last)
#  tmux claude_um  : teammate B's teacher test (10 parallel evals), starts now on the CPU
cd $HOME/claude_stab
tmux kill-session -t claude_a1dw 2>/dev/null
free -g | head -2
mv a1d.log a1d_killed_0239.log 2>/dev/null
rm -f speed/a1_a1d.txt speed/a1_a1d_done.txt
tmux new -d -s claude_a1d "XT_KG_WCHG=1 XT_W2A_BETA=1.0:10,0.5:15,0.25:15,0:260 bash tools/a1_run.sh 300 4096 a1d; XT_A1_EVERY=40 bash tools/a1_watch.sh a1d"
tmux new -d -s claude_um "bash tools/teacher_test.sh arpit_c6 $PWD/ckpt/pkg_arpit_c6/model_jit.pt"
sleep 3; tmux ls | grep claude
