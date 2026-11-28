#!/usr/bin/env bash
# RTPF (26 Nov): fine-tune the push-distilled network (RTPD @957) with the H0b torque costs (velocity x2, per-joint
# lambda cap 0.3 / target 35 %, substep sustained cost, extension cost) + the rear-thigh stance drive reward (1.0) so the
# push stays; BC anchor = RTPD @957. 150 updates, LR 1e-5, std 0.12.
cd $HOME/claude_stab
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_rtpd | tail -1)
J=$(ls $R/model_*.pt | grep -v _jit | sort -V | tail -1)
rm -f flc_rtpf.txt
tmux new -d -s claude_rtpf "XT_TQ_WRTD=1.0 XT_S2_VW=2.0 XT_TQH_LAM_MAX=0.3 XT_TQH_TARGET=0.35 bash tools/tqh_run.sh 150 4096 rtpf $PWD/$J"
sleep 2
tmux new -d -s claude_rtpfw "bash tools/tq1_watch.sh rtpf"
sleep 75
echo "init $J"
grep -m3 -A12 Traceback rtpf.log
grep -E "Learning iteration" rtpf.log | tail -1
tmux ls | grep claude_
df -h ~ | tail -1
