#!/usr/bin/env bash
cd $HOME/claude_stab/obj5
until grep -q "runs," hw2/jf_m36b_jo10.out 2>/dev/null; do sleep 15; done
tmux kill-session -t =claude_jf
until [ -f day1/jfp.done ]; do sleep 30; done
echo JF_EXIT > day1/joff_full.done
