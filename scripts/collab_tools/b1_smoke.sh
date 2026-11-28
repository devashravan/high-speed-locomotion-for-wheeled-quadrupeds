#!/usr/bin/env bash
# Objective B1 smoke test: apply the patch on Mars, run 3 updates with 512 envs, show the lag read-outs and that the
# checkpoint loads and the delay buffers carry the intended lags. Deletes its own run folder afterwards.
cd $HOME/claude_stab
pgrep -f "eval_scenario|train.py --task" > /dev/null && { echo "something is already running, not starting"; exit 1; }
~/venvs/dhav/bin/python tools/patch_objb1.py $PWD
bash tools/b1_run.sh 13 512 b1smoke
echo "--- std / lr lines"; grep -a "action std\|learning rate\|Learning rate\|FORCE_LR\|lr " b1smoke.log | head -8
echo "--- exit line"; grep -a "b1smoke exit" b1smoke.log
echo "--- errors"; grep -a -i "traceback\|error\|assert" b1smoke.log | head -10
echo "--- last iteration read-outs"
tac b1smoke.log | grep -a -m1 -n "Iteration time" > /dev/null
grep -a "b1_lag\|b1_delay\|jbc_\|Mean reward\|Mean episode length\|Mean action std\|Episode_Termination\|sprint_cnt\|s_ppo" b1smoke.log | grep -a "jbc_rmse_non\|jbc_kl_non\|jbc_std_non\|b1_lag_mismatch\|Mean reward\|Mean action std" | tail -30
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1smoke 2>/dev/null | tail -1)
echo "--- run dir $R"; ls $R | head
[ -n "$R" ] && rm -rf "$R"
