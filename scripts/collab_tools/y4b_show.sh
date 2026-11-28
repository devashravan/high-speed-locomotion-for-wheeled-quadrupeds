#!/usr/bin/env bash
cd $HOME/claude_stab
F=speed/y4_step1b.txt
tmux ls 2>/dev/null | grep claude_y4b
sed -n '1,9p' $F
grep -E "dash0|dash10" $F | grep -E " (off|on ) " | cut -c1-235
grep -A8 "physics-step" $F
grep -A26 "heat-relevant" $F | grep -E "label|thigh|calf"
grep -E "^== |calf|wheel" $F | grep -E "^==|vx  [67]" | cut -c1-200
tail -2 $F
