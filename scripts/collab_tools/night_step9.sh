#!/usr/bin/env bash
# Local chain: wait for the e6 battery, fetch it, then the full Objective D screen (turns, straight / lateral /
# tracking sweep at four delays, hard turns, posture) for e6 @2000 and e2 @1687, one after the other, so that the
# D-objective gains of the base (yaw, knee stop, tuck, speed tracking) are checked on the candidates.
# -> tools/d12_e6_2000.txt, tools/d5_full_e6.txt, tools/d5_full_e2.txt   (base for comparison: tools/d5_full_d2g.txt)
cd "D:/inter iit/collab/tools"
for i in $(seq 1 200); do bash mars_cmd.sh 'tmux has-session -t =claude_d12 2>/dev/null' || break; sleep 30; done
bash gate_chain.sh fetch e6_2000 > night_d12_e6.txt 2>&1; cat night_d12_e6.txt
for V in "e6 2000" "e2 1687"; do
  set -- $V
  bash mars_cmd.sh "cd claude_stab; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'; bash tools/d5_watch.sh full $1 $2 > /dev/null 2>&1; tail -2 speed/d5_$1_full.txt; find speed/d1 speed/d2 -name timeseries.npz ! -path '*d2g013509_1528*' -delete"
  bash mars_cmd.sh "cat claude_stab/speed/d5_$1_full.txt" > d5_full_$1.txt 2>&1
  echo "FULL_DONE $1 $2 $(grep -c . d5_full_$1.txt)"
done
