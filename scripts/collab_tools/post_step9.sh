#!/usr/bin/env bash
# Local chain (28 Nov night, speed plan step 3, Codex 173; NO training): waits for the p3 gate (p3_gate.sh) to finish,
# then on p2 @2160, sprint-only (gate 5 -> 6) wrapper probes for "less flight, longer contact":
#   h10 / h20  = sprint height command -10 / -20 mm          reach = knees +0.02, thighs -0.01 rad (earlier reach)
#  1. 12-seed dash + posture + duty of every probe (psearch r1)                       -> tools/ps_r1.txt
#  2. physics-rate audit of p2 and each probe (contact moments now logged)            -> tools/s3_r1.txt
cd "D:/inter iit/collab/tools"
for i in $(seq 1 480); do grep -qa "S_GATE_DONE" p3g_gate.txt 2>/dev/null && break; sleep 30; done
sleep 60
for i in $(seq 1 120); do bash mars_cmd.sh 'tmux ls 2>/dev/null | grep -q "^claude_"' || break; sleep 30; done
G="gate=5:6"
XT_PS_BASE=pkg_p2_2160_c70 bash psearch.sh r1 "id@" "h10@$G,ph=-0.01" "h20@$G,ph=-0.02" "reach@$G,fc=0.02,rc=0.02,ft=-0.01,rt=-0.01" > post9_ps.txt 2>&1; tail -8 post9_ps.txt
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
scp -q $K mars_mkt.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_mkt.sh tools/mkt.sh && bash tools/mkt.sh r1h10 pkg_p2_2160_c70 '$G,ph=-0.01' && bash tools/mkt.sh r1h20 pkg_p2_2160_c70 '$G,ph=-0.02' && bash tools/mkt.sh r1reach pkg_p2_2160_c70 '$G,fc=0.02,rc=0.02,ft=-0.01,rt=-0.01'" | tail -3
bash s3_sub.sh r1 p2_2160=pkg_p2_2160_c70 h10=pkg_ps_r1h10 h20=pkg_ps_r1h20 reach=pkg_ps_r1reach
echo POST_STEP9_DONE
