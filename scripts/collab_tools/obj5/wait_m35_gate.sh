#!/usr/bin/env bash
# Laptop: wait for the m35 gate battery of one checkpoint on Mars, pull it, print the gate report. Usage: bash wait_m35_gate.sh <it>
IT=$1
cd "/d/inter iit/collab/obj5"
PYV="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
until ssh -i "$K" $M "grep -q M35_C${IT}_EXIT claude_stab/obj5/m35_c$IT.log" 2>/dev/null; do sleep 60; done
scp -q -i "$K" $M:claude_stab/obj5/zero5_m35_$IT.json .
"$PYV" m35_gates.py $IT
