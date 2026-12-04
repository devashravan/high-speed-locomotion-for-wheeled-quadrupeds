#!/usr/bin/env bash
# Laptop: the m30 eval chain (18 jobs) must not overlap the xr119 battery (10 jobs) on Mars (RAM: OOM on 27 Nov).
# It is still in its wait loop: kill that tmux, relaunch it behind a guard that waits for XR119_EXIT first.
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "test -f claude_stab/obj5/m30_eval.log && grep -q start claude_stab/obj5/m30_eval.log && echo ALREADY_STARTED && exit 0; tmux kill-session -t claude_m30eval; tmux new -d -s claude_m30eval 'until grep -q XR119_EXIT \$HOME/claude_stab/obj5/xr119b.log 2>/dev/null; do sleep 30; done; bash \$HOME/claude_stab/obj5/m30_eval.sh'; sleep 1; tmux ls | grep claude"
