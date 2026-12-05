#!/usr/bin/env bash
# Skills block moved to the laptop: stop qual2 once block P is done (before its zero5 step), then release the waiters.
cd $HOME/claude_stab/obj5
until grep -q "runs," hw2/qP_m36b.out 2>/dev/null; do sleep 10; done
tmux kill-session -t =claude_qual2
echo "QUAL_EXIT (skills on laptop)" > day1/qual2.done
