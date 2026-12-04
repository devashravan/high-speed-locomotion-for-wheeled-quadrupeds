#!/usr/bin/env bash
# Laptop: stop the remaining m30 checkpoint evaluations on Mars (6399 is done and decides the start point; 6100 was
# measured by the +100 check), kill only MY m30 zero5 / evaluator processes, release the rt03 battery waiter.
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "tmux kill-session -t claude_m30eval 2>/dev/null; pkill -f 'zero5.py run m30_6' ; pkill -f 'pkg_m30_6[0-9]*/final.pt' ; sleep 3; ps aux | grep -c 'pkg_m30_6' ; echo 'M30_EVAL_EXIT (stopped after 6399 by Claude: start point decided)' >> claude_stab/obj5/m30_eval.log; sleep 40; grep -a start claude_stab/obj5/rt03b.log; tmux ls | grep claude"
