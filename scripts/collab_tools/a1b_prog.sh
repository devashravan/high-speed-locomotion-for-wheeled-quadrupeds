#!/usr/bin/env bash
cd $HOME/claude_stab
date +%H:%M; tmux ls 2>/dev/null | grep claude_a1
for R in a1b a1c; do
  [ -f $R.log ] || continue
  echo "################ $R: $(grep -c 'Learning iteration' $R.log) updates logged; $(grep "$R exit" $R.log | tail -1)"
  $HOME/venvs/dhav/bin/python tools/a1_curves.py $R.log 20 2>/dev/null | cut -c1-64
  grep -E "^${R}_[0-9]+ +\||^${R}_[0-9]+ +(dash0|push3)|^  (2\.50|3\.50|4\.50|5\.00|6\.00) |wz[+-]" speed/a1_$R.txt 2>/dev/null
done
