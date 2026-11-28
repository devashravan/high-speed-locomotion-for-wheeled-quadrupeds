#!/usr/bin/env bash
# TQFit: 3-update smoke on 1024 envs; if clean, 20 updates on 4096 envs + checkpoint watcher.
cd $HOME/claude_stab
timeout 900 bash tools/tqf_run.sh 3 1024 tqfsmoke
if grep -q Traceback tqfsmoke.log; then grep -m1 -A25 Traceback tqfsmoke.log; echo SMOKE_FAILED; exit 1; fi
grep -E "tqw_|tqf_|Learning iteration|s_tqf" tqfsmoke.log | tail -9
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqfsmoke
tmux new -d -s claude_tqf "bash tools/tqf_run.sh 20 4096 tqf"
sleep 2
tmux new -d -s claude_tqfw "bash tools/tq1_watch.sh tqf"
echo LAUNCHED
