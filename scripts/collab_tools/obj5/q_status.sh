#!/usr/bin/env bash
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -T -i "$K" -o ConnectTimeout=10 $M 'date +%H:%M; cd claude_stab/obj5; tail -c 400 qscreen.log; echo; ls zero5_q*_*.json 2>/dev/null; ls -d z5tmp* 2>/dev/null | head; pgrep -fc "eval_scenario" ; free -g | head -2; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader'
