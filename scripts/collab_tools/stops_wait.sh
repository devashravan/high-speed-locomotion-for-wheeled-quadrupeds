#!/usr/bin/env bash
# Wait until the stop sweep ends (done, traceback, or tmux session gone), then print the table.
cd $HOME/claude_stab
until grep -q -E "STOPS_DONE|Traceback" speed/stops.txt 2>/dev/null; do
  sleep 20
  tmux has-session -t claude_stops 2>/dev/null || break
done
echo "runs: $(ls speed/stops | wc -l)"
cat speed/stops.txt
