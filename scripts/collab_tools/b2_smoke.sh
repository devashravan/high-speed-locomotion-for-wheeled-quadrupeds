#!/usr/bin/env bash
# Objective B2 smoke: patch, 14 updates x 1024 envs from b1d_1076; push read-outs, costs, BC share. Removes run folder.
cd $HOME/claude_stab
pgrep -f "train.py --task" > /dev/null && { echo "training already running, not starting"; exit 1; }
for f in patch_objb1.py patch_objb1b.py patch_objb1c.py patch_objb2.py; do ~/venvs/dhav/bin/python tools/$f $PWD; done
INIT=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1d | tail -1)/model_1076.pt
XT_B_INIT=$INIT XT_B_ANCHOR=$INIT XT_B_TASK=ObjB2 XT_B_BCMASK=1 XT_B_BC_LAGMAX=0 XT_Y_BC=100 bash tools/b1_run.sh 14 1024 b2smoke
echo "--- exit"; grep -a "b2smoke exit\|^start" b2smoke.log
echo "--- errors"; grep -a -B2 -A14 "Traceback" b2smoke.log | tail -30
echo "--- reward table b2 rows"; grep -a "| *[0-9]* *| b2_" b2smoke.log | head
echo "--- read-outs (last 3 iterations)"
grep -a "b2_stats\|  b2_vy\|  b2_roll\|  b2_dip\|  b2_yaw\|b1_bc_frac\|jbc_grad_ratio\|jbc_grad_cos\|b1_contact_fail\|Mean episode length" b2smoke.log | tail -45
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b2smoke 2>/dev/null | tail -1)
[ -n "$R" ] && rm -rf "$R"
