#!/usr/bin/env bash
# Mars: stop the remaining m30 checkpoint evaluations (only my m30 zero5 / evaluator processes), release the rt03 waiter.
tmux kill-session -t claude_m30eval 2>/dev/null
P1="zero5.py run m30"; P2="pkg_m30_6"
pkill -f "$P1"
pkill -f "$P2"
sleep 3
echo "left: $(pgrep -f "$P2" | wc -l)"
grep -q M30_EVAL_EXIT ~/claude_stab/obj5/m30_eval.log || echo "M30_EVAL_EXIT (stopped after 6399 by Claude: start point decided)" >> ~/claude_stab/obj5/m30_eval.log
sleep 40
grep -a start ~/claude_stab/obj5/rt03b.log
tmux ls | grep claude
