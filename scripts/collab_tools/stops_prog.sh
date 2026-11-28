#!/usr/bin/env bash
cd $HOME/claude_stab
echo "dirs $(ls speed/stops | wc -l) / 252, finished $(ls speed/stops/*/metrics.json 2>/dev/null | wc -l)"
tmux ls 2>/dev/null | grep claude_stops
tail -c 400 speed/stops.txt
