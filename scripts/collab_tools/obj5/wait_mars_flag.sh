#!/usr/bin/env bash
# Laptop: wait until a flag string appears in a Mars file, then pull the given result files into collab/obj5.
# Usage: bash wait_mars_flag.sh <flag> <file under claude_stab/> [result files under claude_stab/obj5/ ...]
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
flag=$1; f=$2; shift 2
until ssh -i "$K" $M "grep -a -q $flag claude_stab/$f" 2>/dev/null; do sleep 30; done
cd "/d/inter iit/collab/obj5"
for r in "$@"; do scp -q -i "$K" $M:claude_stab/obj5/$r . ; done
echo "$flag seen; pulled: $*"
