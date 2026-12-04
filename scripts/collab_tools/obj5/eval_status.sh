#!/usr/bin/env bash
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "grep -a 'start\|DONE\|EXIT' claude_stab/obj5/m30_eval.log; grep -a 'start\|EXIT' claude_stab/obj5/rt03b.log 2>/dev/null; tail -3 claude_stab/obj5/m30d_chain.log 2>/dev/null; grep -a 'M30D_EXIT\|TRAIN_EXIT' claude_stab/m16p/m30d.log 2>/dev/null; grep -a -c '^M30D' claude_stab/m16p/m30d.log 2>/dev/null; uptime"
