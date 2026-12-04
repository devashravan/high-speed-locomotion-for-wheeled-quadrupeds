#!/usr/bin/env bash
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" -o ConnectTimeout=10 $M 'cd claude_stab/obj5; tail -6 prelaunch.log; ls -la zero5_pl*.json 2>/dev/null; tmux ls | grep claude; df -Pm / | tail -1; date +%H:%M'
