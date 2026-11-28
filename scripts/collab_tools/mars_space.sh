#!/usr/bin/env bash
# Local: where is my Mars space going (read-only unless "prune" is given)?
#   mars_space.sh          sizes of my own run directories and evaluation folders
#   mars_space.sh prune    delete INTERMEDIATE checkpoints of tonight's parked / screened runs only:
#                          d6a (keep 1610, 1680, last), d6b (keep 1650, 1770, last), e1 (keep 1600, 1650, 1700, 1770, last)
cd "D:/inter iit/collab/tools"
if [ "${1:-}" = prune ]; then
  bash mars_cmd.sh 'cd claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed; df -Pm / | awk "NR==2 {print \$4 \" MB free before\"}";
keep() { D=$(ls -d *_$1 2>/dev/null | tail -1); [ -n "$D" ] || return; shift; LAST=$(ls $D/model_*.pt | grep -v jit | sed "s/.*model_\([0-9]*\)\.pt/\1/" | sort -n | tail -1); for f in $D/model_*.pt; do n=$(echo $f | sed "s/.*model_\([0-9]*\).*/\1/"); k=0; for w in "$@" $LAST; do [ "$n" = "$w" ] && k=1; done; [ $k -eq 0 ] && rm -f $f; done; echo "$D: $(ls $D/model_*.pt | wc -l) files kept"; };
keep d6a 1610 1680; keep d6b 1650 1770; keep e1 1600 1650 1700 1770; rm -f /tmp/claude_p0.tgz; df -Pm / | awk "NR==2 {print \$4 \" MB free after\"}"'
else
  bash mars_cmd.sh 'cd claude_stab; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; du -sm logs/him_rsl_rl/mjlab/dhav1w/highspeed/* 2>/dev/null | sort -n | tail -14; du -sm speed/* ckpt 2>/dev/null | sort -n | tail -8; ls -la /tmp/claude_p0.tgz 2>/dev/null | cut -c20-70'
fi
