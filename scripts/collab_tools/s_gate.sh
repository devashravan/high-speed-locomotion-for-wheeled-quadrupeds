#!/usr/bin/env bash
# Local (28 Nov): full check of a trained STUDENT package on Mars (ckpt/<package>), same three parts as t_gate.sh:
#  1. posture at commands 3 / 5 / 7, plain / 30 ms / 10 kg / 10 kg forward, against e6   -> tools/p1_<label>.txt
#  2. sprint-turn yaw (commands 6 / 7 with yaw 0.5) against e6                            -> tools/ey_<label>.txt
#  3. judges' battery x 3 noise seeds + obstacle wheel gap                                -> tools/night_d12_<label>.txt
# Usage: s_gate.sh <label> <package dir name>      e.g. s_gate.sh p1_2159 pkg_p1_2159_c70
cd "D:/inter iit/collab/tools"
N=${1:?label}; P=${2:?package}
bash mars_cmd.sh "cd claude_stab; [ -f ckpt/$P/model_jit.pt ] || { echo 'missing package'; exit 1; }; while tmux has-session -t =claude_ps 2>/dev/null || pgrep -f 'eval_(scenario|policy)_dhav1w[.]py' > /dev/null; do sleep 10; done; tmux new-session -d -s claude_p1 \"bash tools/p1_posture.sh e6_2000=\$PWD/ckpt/pkg_e6_2000_c70/model_jit.pt $N=\$PWD/ckpt/$P/model_jit.pt\"" || exit 1
sleep 20
bash p1_posture.sh fetch > /dev/null; cp p1_posture.txt p1_$N.txt; grep -a "^T__c[357] \|^T__c7_" p1_$N.txt | cut -c1-240
bash e_yaw.sh $N e6_2000=pkg_e6_2000_c70 $N=$P
bash gate_chain.sh start $N=$P
for i in $(seq 1 240); do bash mars_cmd.sh 'tmux has-session -t =claude_d12 2>/dev/null' || break; sleep 30; done
bash gate_chain.sh fetch $N > night_d12_$N.txt 2>&1; cat night_d12_$N.txt
echo "S_GATE_DONE $N"
