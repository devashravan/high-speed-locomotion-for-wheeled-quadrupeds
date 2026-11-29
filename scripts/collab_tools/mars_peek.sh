#!/usr/bin/env bash
# Local: READ-ONLY peek at partial obstacle-group results on Mars. Usage: mars_peek.sh <batch> [<batch> ...]
cd "D:/inter iit/collab/tools"
for B in "$@"; do
  XT_HOST=mars bash mars_cmd.sh "grep -a 'measured\|FAIL\|EGJ_' claude_stab/speed/egj_$B.txt 2>/dev/null | cut -c1-110"
done
XT_HOST=mars bash mars_cmd.sh "date +%H:%M; tmux ls 2>/dev/null | grep -c '^claude_e'; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
