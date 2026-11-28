#!/usr/bin/env bash
# Wait for the A1b (and A1c control) watchers, then print curves and checkpoint tables.
cd $HOME/claude_stab
until grep -q WATCH_DONE speed/a1_a1c.txt 2>/dev/null; do
  sleep 30
  tmux has-session -t claude_a1bw 2>/dev/null || break
done
for R in a1b a1c; do
  echo "################ $R"
  grep -E "Traceback|$R exit" $R.log | tail -2
  $HOME/venvs/dhav/bin/python tools/a1_curves.py $R.log 20 | cut -c1-64
  grep -E "^${R}_[0-9]+ +\||^${R}_[0-9]+ +(dash0|push3)|^  (2\.50|3\.50|4\.50|5\.00|6\.00) |wz[+-]" speed/a1_$R.txt
done
df -h ~ | tail -1
