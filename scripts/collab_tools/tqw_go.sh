#!/usr/bin/env bash
# TQW Stage A: 4-update smoke on 1024 envs; if clean, the 40-update run on 4096 envs + checkpoint watcher.
cd $HOME/claude_stab
timeout 900 bash tools/tqw_run.sh 4 1024 tqwsmoke
if grep -q Traceback tqwsmoke.log; then grep -m1 -A20 Traceback tqwsmoke.log; echo SMOKE_FAILED; exit 1; fi
grep -E "tqw_|Learning iteration" tqwsmoke.log | tail -8
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqwsmoke
tmux new -d -s claude_tqwa "bash tools/tqw_run.sh 40 4096 tqwa"
sleep 2
tmux new -d -s claude_tqwaw "bash tools/tq1_watch.sh tqwa"
echo LAUNCHED
