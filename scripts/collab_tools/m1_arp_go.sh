#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh m1_arp3.sh c1_screen.sh c1_sum.py posture_audit.py > /dev/null
bash mars_cmd.sh 'cd claude_stab; tmux has-session -t =claude_m1arp3 2>/dev/null || tmux new -d -s claude_m1arp3 "bash tools/m1_arp3.sh"; for i in $(seq 1 100); do grep -q M1ARP3_DONE speed/m1_arp3.txt 2>/dev/null && break; tmux has-session -t =claude_m1arp3 2>/dev/null || break; sleep 15; done; cat speed/m1_arp3.txt; df -h / | tail -1' > m1_arp3.txt 2>&1
grep -c . m1_arp3.txt; tail -2 m1_arp3.txt
