#!/usr/bin/env bash
# RTPD: 4-update smoke on 1024 envs; if clean, the 40-update run on 4096 envs + checkpoint watcher.
cd $HOME/claude_stab
timeout 900 bash tools/rtpd_go.sh 4 1024 rtpdsmoke
if grep -q Traceback rtpdsmoke.log; then grep -m1 -A20 Traceback rtpdsmoke.log; echo SMOKE_FAILED; exit 1; fi
grep -E "rtpd_|Learning iteration" rtpdsmoke.log | tail -7
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_rtpdsmoke
tmux new -d -s claude_rtpd "bash tools/rtpd_go.sh 40 4096 rtpd"
sleep 2
tmux new -d -s claude_rtpdw "bash tools/tq1_watch.sh rtpd"
echo LAUNCHED
