#!/usr/bin/env bash
# Local (28 Nov): per-motor use and ground forces in the sprint (tools/s2_power.py on Mars, tmux claude_s2) for the
# working base p2 @2160, e6 @2000 and d2g @1528.   [XT_S2_CMD=7]   -> tools/s2_power_c<cmd>.txt
cd "D:/inter iit/collab/tools"
C=${XT_S2_CMD:-7}
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
python -m py_compile s2_power.py || { echo "SYNTAX ERROR"; exit 1; }
scp -q $K s2_power.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab; tmux has-session -t =claude_s2 2>/dev/null && { echo 'claude_s2 already running'; exit 1; }; tmux new-session -d -s claude_s2 \"while pgrep -f 'eval_(scenario|policy)_dhav1w[.]py' > /dev/null; do sleep 10; done; rm -rf speed/s2; XT_S2_CMD=$C ~/venvs/dhav/bin/python -W ignore tools/s2_power.py speed/s2 p2_2160=\$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt e6_2000=\$PWD/ckpt/pkg_e6_2000_c70/model_jit.pt d2g_1528=\$PWD/ckpt/pkg_2026-11-28_01-35-09_d2g_1528_c70/model_jit.pt > speed/s2_power_c$C.txt 2>&1; rm -rf speed/s2\"" || exit 1
sleep 30
for i in $(seq 1 120); do bash mars_cmd.sh 'tmux has-session -t =claude_s2 2>/dev/null' || break; sleep 15; done
bash mars_cmd.sh "cat claude_stab/speed/s2_power_c$C.txt" > s2_power_c$C.txt 2>&1
cat s2_power_c$C.txt
