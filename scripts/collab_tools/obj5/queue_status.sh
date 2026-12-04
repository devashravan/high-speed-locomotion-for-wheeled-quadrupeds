#!/usr/bin/env bash
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "cd claude_stab/obj5; for f in m34_eval.log slscreen.log sevsweep.log qpscreen.log; do echo \"== \$f\"; grep -a 'start\|DONE\|EXIT' \$f 2>/dev/null | tail -3; done; tmux ls | grep claude"
