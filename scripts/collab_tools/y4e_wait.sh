#!/usr/bin/env bash
cd $HOME/claude_stab
until grep -q -E "Y4_STEP1E_DONE|BUILD FAILED" speed/y4_step1e.txt 2>/dev/null; do
  sleep 15
  tmux has-session -t claude_y4e 2>/dev/null || break
done
grep -v -E "^w.*(hip|thigh min)" speed/y4_step1e.txt | cut -c1-58,150-240 | head -0
sed -n '1,9p' speed/y4_step1e.txt
grep -E " (off|on ) \|" speed/y4_step1e.txt | awk -F'|' '{print $1 "|" $2 "|" $3 "|" $4 "|" $7}'
sed -n '/heat-relevant/,$p' speed/y4_step1e.txt
