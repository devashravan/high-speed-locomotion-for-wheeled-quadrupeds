#!/usr/bin/env bash
# Local: stop MY obstacle batch on Mars (tmux claude_eg, the kv damper variants under mirrored braking - the damper is
# already ruled out by its dash) and the evaluator processes it started; keep what it has written so far.
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; tmux kill-session -t =claude_eg 2>/dev/null; sleep 2; pkill -f "eval_scenario_dhav1w[.]py.*claude_stab" ; sleep 1; echo "my evaluators left: $(pgrep -fc "eval_scenario_dhav1w[.]py.*claude_stab")"; tmux ls 2>/dev/null | grep "^claude_"; grep -a "measured" speed/egj_bmk.txt 2>/dev/null | cut -c1-90; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
