#!/usr/bin/env bash
# Objective B1c smoke: patch, 14 updates x 1024 envs from b1a_958 with the low-delay BC hold (target b1a_958, lambda
# $1, default 5): shows the share of samples under the hold, the BC / PPO gradient ratio and cosine, the BC loss and the
# drift. Removes its run folder.
cd $HOME/claude_stab
pgrep -f "eval_scenario|train.py --task" > /dev/null && { echo "something is already running, not starting"; exit 1; }
for f in patch_objb1.py patch_objb1b.py patch_objb1c.py; do ~/venvs/dhav/bin/python tools/$f $PWD; done
INIT=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1a | tail -1)/model_958.pt
XT_B_INIT=$INIT XT_B_ANCHOR=$INIT XT_B_TASK=ObjB1c XT_B_BCMASK=1 XT_Y_BC=${1:-5} bash tools/b1_run.sh 14 1024 b1csmoke
echo "--- exit"; grep -a "b1csmoke exit\|^start" b1csmoke.log
echo "--- errors"; grep -a "Traceback\|Error\b\|AssertionError" b1csmoke.log | head -5; grep -a -B2 -A12 "Traceback" b1csmoke.log | tail -30
echo "--- read-outs (last 4 iterations)"
grep -a "b1_bc_frac\|jbc_grad_ratio\|jbc_grad_cos\|jbc_grad_ppo\|jbc_grad_bc\|symmetry\|jbc_rmse_non_legs\|jbc_kl_non\|jbc_lambda\|b1_contact_fail" b1csmoke.log | tail -40
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1csmoke 2>/dev/null | tail -1)
[ -n "$R" ] && rm -rf "$R"
