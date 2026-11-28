#!/usr/bin/env bash
# Launch c_diag.sh on b1d_1076 in tmux claude_cdiag (Mars). Checks the evaluator has the wheel log first.
cd $HOME/claude_stab
grep -c XT_EVAL_WHEEL_LOG rith/scripts/eval_scenario_dhav1w.py; grep -c '"body_contact"' rith/scripts/eval_scenario_dhav1w.py
tmux kill-session -t claude_cdiag 2>/dev/null
tmux new-session -d -s claude_cdiag "bash tools/c_diag.sh b1d_1076 ckpt/pkg_b1d_1076_c70/model_jit.pt 18 > speed/cdiag_b1d_1076.log 2>&1"
sleep 20; ps aux | grep -c [e]val_scenario; free -g | sed -n 2p
