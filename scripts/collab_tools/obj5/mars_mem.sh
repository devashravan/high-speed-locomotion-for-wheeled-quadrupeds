#!/usr/bin/env bash
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "free -g | head -2; nproc; ps aux --sort=-rss | grep -c eval_obj4; ps aux --sort=-rss | grep eval_obj4 | grep -v grep | head -2 | awk '{print \$6/1024 \" MB\"}'; uptime"
