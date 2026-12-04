#!/usr/bin/env bash
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "uptime; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; free -g | head -2; ps -eo pcpu,user,comm --sort=-pcpu | head -15; tail -c 400 claude_stab/m16p/m30.log | tr '\r' '\n' | grep -a 'Learning iteration\|ETA' | tail -2; grep -a ZERO5_DONE claude_stab/obj5/xr119b.log | wc -l"
