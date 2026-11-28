#!/usr/bin/env bash
# Objective B1b smoke: patch, check the manager order in mjlab (terminations before rewards), 13 updates x 1024 envs from
# b1a_958, show the contact-termination read-outs and the reward table lines about termination. Removes its run folder.
cd $HOME/claude_stab
pgrep -f "eval_scenario|train.py --task" > /dev/null && { echo "something is already running, not starting"; exit 1; }
~/venvs/dhav/bin/python tools/patch_objb1.py $PWD
~/venvs/dhav/bin/python tools/patch_objb1b.py $PWD
M=$(~/venvs/dhav/bin/python -c "import mjlab, os; print(os.path.dirname(mjlab.__file__))")
echo "--- mjlab step order (termination vs reward)"
grep -n "termination_manager.compute\|reward_manager.compute\|def step" $M/envs/manager_based_rl_env.py | head
INIT=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1a | tail -1)/model_958.pt
XT_B_INIT=$INIT XT_B_TASK=ObjB1b bash tools/b1_run.sh ${1:-13} 1024 b1bsmoke
grep -a "b1_contact_fail\|b1_contact " b1bsmoke.log | sort | uniq -c | head -6
echo "--- exit"; grep -a "b1bsmoke exit\|^start" b1bsmoke.log
echo "--- errors"; grep -a "Traceback\|Error\|AssertionError" b1bsmoke.log | head -5
echo "--- termination-related reward terms in the table"; grep -a -i "terminat\|is_alive\|alive" b1bsmoke.log | sort | uniq | head -12
echo "--- read-outs per iteration (contact terms, pairs, lags, early; Episode_Termination/b1_contact; drift)"
grep -a "b1b_\|Episode_Termination/b1_contact\|Episode_Termination/fell_over\|Episode_Termination/base_contact\|Mean episode length\|Mean reward\|jbc_rmse_non_legs\|b1_lag_mismatch" b1bsmoke.log | tail -64
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1bsmoke 2>/dev/null | tail -1)
[ -n "$R" ] && rm -rf "$R"
