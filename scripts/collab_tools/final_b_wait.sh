#!/usr/bin/env bash
cd $HOME/claude_stab; F=speed/gate_final_b1d_1076_c70.txt
for i in $(seq 1 ${1:-80}); do grep -q GATE_DONE $F 2>/dev/null && break; sleep 30; done
date +%H:%M; cat $F; df -h / | tail -1
