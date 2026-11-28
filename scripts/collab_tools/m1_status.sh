#!/usr/bin/env bash
# Read-only status of my jobs on Mars: tmux sessions, training / evaluator processes, the d2g run and its dash table.
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; date +%H:%M; tmux ls 2>/dev/null | grep claude; echo "training procs: $(pgrep -u $USER -fc "train[.]py.*--run_name")  evaluator procs: $(pgrep -fc "python.*eval_scenario_dhav1w[.]py")"; cat d2g.settings 2>/dev/null | cut -c1-120; echo "d2g updates done: $(grep -ac "Learning iteration" d2g.log)"; grep -a "^d2g exit" d2g.log; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2g/ 2>/dev/null | grep -c "_jit.pt"; tail -2 speed/d5_d2g_dash.txt 2>/dev/null | cut -c1-120; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader'
