#!/usr/bin/env bash
# Local, read-only: what is running on Mars right now (my sessions, evaluator count, disk, newest result files).
cd "D:/inter iit/collab/tools"
XT_HOST=mars bash mars_cmd.sh 'date +%H:%M; tmux ls 2>/dev/null | grep "^claude_" | cut -c1-60; echo "evaluators: $(pgrep -fc "eval_scenario_dhav1w[.]py")"; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; cd claude_stab; ls -t speed | head -6 | tr "\n" " "; echo; ls ckpt | grep -c "pkg_mx_"; uptime | cut -c1-80'
echo "--- local:"; ls -la es_mx.txt mx_screen_raw.txt 2>&1 | cut -c24-100; tail -c 600 es_mx.txt 2>/dev/null
