#!/usr/bin/env bash
# Local, read-only: is the TRAINED wheel-compliant clone (TQWA @750, 26 Nov, peak 6.51) still on Mars? Lists matching
# packages and run folders, and the clone's own run folder.
cd "D:/inter iit/collab/tools"
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab; ls -d ckpt/* | grep -i "tqw\|tqf\|rtp\|r3d0b\|clone" | tr "\n" " "; echo; echo "-- runs:"; ls -d logs/him_rsl_rl/mjlab/dhav1w/*/* 2>/dev/null | grep -i "tqw\|tqf\|rtpd\|r3d0\|tqs" | tr "\n" " "; echo; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/*/*tqwa* 2>/dev/null | head -1); [ -n "$R" ] && ls $R | tr "\n" " "'
