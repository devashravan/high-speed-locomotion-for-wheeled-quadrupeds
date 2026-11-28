#!/usr/bin/env bash
# Local (28 Nov): full check of a posture TEACHER (a pwrap variant of e6, Mars package ckpt/pkg_ps_<name>), no training:
#  1. posture at commands 3 / 5 / 7, plain / 30 ms / 10 kg / 10 kg forward, against e6   -> tools/p1_<name>.txt
#  2. sprint-turn yaw (commands 6 / 7 with yaw 0.5) against e6                            -> tools/ey_t_<name>.txt
#  3. judges' battery x 3 noise seeds + obstacle wheel gap                                -> tools/night_d12_<name>.txt
# One evaluator batch at a time. Usage: t_gate.sh <name>      (name as in the psearch batch, without "ps_")
cd "D:/inter iit/collab/tools"
N=${1:?name}; P=pkg_ps_$N
bash mars_cmd.sh "cd claude_stab; [ -f ckpt/$P/model_jit.pt ] || { echo 'missing package'; exit 1; }; while tmux has-session -t =claude_ps 2>/dev/null || pgrep -f 'eval_(scenario|policy)_dhav1w[.]py' > /dev/null; do sleep 10; done; tmux new-session -d -s claude_p1 \"bash tools/p1_posture.sh e6_2000=\$PWD/ckpt/pkg_e6_2000_c70/model_jit.pt t_$N=\$PWD/ckpt/$P/model_jit.pt\"" || exit 1
sleep 20
bash p1_posture.sh fetch > /dev/null; cp p1_posture.txt p1_$N.txt; grep -a "T__c" p1_$N.txt
bash e_yaw.sh t_$N e6_2000=pkg_e6_2000_c70 t_$N=$P
bash gate_chain.sh start t_$N=$P
for i in $(seq 1 240); do bash mars_cmd.sh 'tmux has-session -t =claude_d12 2>/dev/null' || break; sleep 30; done
bash gate_chain.sh fetch t_$N > night_d12_$N.txt 2>&1; cat night_d12_$N.txt
echo "T_GATE_DONE $N"
