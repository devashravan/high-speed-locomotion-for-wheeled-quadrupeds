#!/usr/bin/env bash
# Local (29 Nov, speed plan step 2, NO training): reward audit of the sprint in the D2 training env on Mars' GPU
# (tools/s5_rew.py). Reward weights = those of the p1 / p2 runs (tools/d5_run_p2.sh).
# Usage: s5_rew.sh <batch> <label>=<package dir name> [...]    -> tools/s5_<batch>.txt
cd "D:/inter iit/collab/tools"
B=${1:?batch}; shift; [ $# -ge 1 ] || { echo "no packages"; exit 1; }
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
scp -q $K s5_rew.py mars@10.61.0.192:claude_stab/tools/ || exit 1
A=""; for V in "$@"; do A="$A ${V%%=*}=\$PWD/ckpt/${V#*=}/model_jit.pt"; done
E="XT_D2_SFRAC=0.4 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25 XT_D2_MIX=0.15,0.10,0.20,0.25,0.20,0.10 XT_D2_TURN_VX=2.0,5.5 XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15 XT_D2_CALF_ALL=1 XT_D2_CALF_PRED=0.02 XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0 XT_D2_RAMP_DEC=3.5 XT_D2_W_BRAKE=2.0 XT_D2_W_PITCH=2.0 XT_D2_STOP_FRAC=0.5 XT_D2_SPRINT_SHORT=0.4 XT_D2_E_ON=1 XT_D2_E_WPROJ=0 XT_D2_E_WFADE=0 XT_D2_E_ETA95=0 XT_D2_E_ETA985=0 XT_D2_E_WHEEL0=0 XT_D2_E_LEG0=0 XT_D2_E_L985=0 XT_D2_E_W_OVER=0 XT_D2_E_W_SPEED=0 XT_D2_E_W_FA=0 XT_D2_E_W_TRK=0"
bash mars_cmd.sh "cd claude_stab; for V in $*; do [ -f ckpt/\${V#*=}/model_jit.pt ] || { echo \"missing \$V\"; exit 1; }; done; tmux has-session -t =claude_d5 2>/dev/null && { echo 'training session busy'; exit 1; }; tmux has-session -t =claude_s5 2>/dev/null && { echo 'claude_s5 already running'; exit 1; }; nvidia-smi --query-gpu=memory.used --format=csv,noheader; tmux new-session -d -s claude_s5 \"export MUJOCO_GL=egl $E XT_S5_ENVS=${XT_S5_ENVS:-1024} XT_S5_STEPS=${XT_S5_STEPS:-700}; ~/venvs/dhav/bin/python -W ignore tools/s5_rew.py \$PWD $A > speed/s5_$B.txt 2>&1; echo S5_EXIT \\\$? >> speed/s5_$B.txt\"" || exit 1
sleep 40
for i in $(seq 1 120); do bash mars_cmd.sh 'tmux has-session -t =claude_s5 2>/dev/null' || break; sleep 15; done
bash mars_cmd.sh "cat claude_stab/speed/s5_$B.txt" > s5_$B.txt 2>&1
grep -a "^== \|S5_\|Traceback\|Error" s5_$B.txt | cut -c1-200; tail -4 s5_$B.txt | cut -c1-200
