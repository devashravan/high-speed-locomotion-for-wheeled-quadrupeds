#!/usr/bin/env bash
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "grep -a 'start\|DONE\|EXIT' claude_stab/obj5/folddelay.log; ls claude_stab/obj5/z5_runs/fdm26 claude_stab/obj5/z5_runs/fdx6 2>/dev/null | wc -l; uptime"
