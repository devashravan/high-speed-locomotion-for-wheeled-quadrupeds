#!/usr/bin/env bash
# 125: how the evaluator turns --cmd-vel max into a number; command clip in the c70 package deploy.yaml
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab/rith; sed -n 1045,1065p scripts/eval_scenario_dhav1w.py; sed -n 1225,1240p scripts/eval_scenario_dhav1w.py; grep -n "limits =" scripts/eval_scenario_dhav1w.py'
bash mars_cmd.sh 'cd claude_stab/ckpt/pkg_b1d_1076_c70; find . -name "*.yaml"; Y=$(find . -name "deploy*.yaml" | head -1); grep -n -B1 -A3 "lin_vel_x" $Y'
