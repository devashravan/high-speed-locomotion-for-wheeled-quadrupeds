#!/usr/bin/env bash
# Objective B2 run <name> [iterations]: from b1d_1076 (hold target too), push recovery costs, fast envs pushed,
# fixed lags + contact termination + 0 ms BC hold outside the post-push window; then the checkpoint tests.
cd $HOME/claude_stab; RN=${1:-b2a}; IT=${2:-70}
if [ "${XT_B2_KILL:-0}" = "1" ]; then
  tmux kill-session -t claude_b2 2>/dev/null; pkill -f "train.py --task.*--run_name $RN" ; pkill -f "b2_watch.sh $RN"; sleep 8
  rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN
fi
pgrep -f "train.py --task" > /dev/null && { echo "training already running, not starting"; exit 1; }
~/venvs/dhav/bin/python tools/patch_objb2.py $PWD
~/venvs/dhav/bin/python tools/patch_objb2b.py $PWD
TASK=${XT_B2_TASK:-ObjB2}
free -g | sed -n 2p; df -h / | tail -1
INIT=${XT_B2_INIT:-$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1d | tail -1)/model_1076.pt}
ANCH=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1d | tail -1)/model_1076.pt
tmux kill-session -t claude_b2 2>/dev/null
rm -f speed/b2_$RN.txt
# tmux sessions do not inherit this shell's environment: forward every XT_* variable explicitly
FWD=$(env | grep "^XT_" | grep -v "^XT_B2_TASK=" | tr '\n' ' ')
echo "forwarding: $FWD"
tmux new -d -s claude_b2 "$FWD XT_B_INIT=$INIT XT_B_ANCHOR=$ANCH XT_B_TASK=$TASK XT_B_BCMASK=1 XT_B_BC_LAGMAX=0 XT_Y_BC=${XT_Y_BC:-100} bash tools/b1_run.sh $IT 4096 $RN; bash tools/b2_watch.sh $RN"
sleep 2; tmux ls | grep claude
