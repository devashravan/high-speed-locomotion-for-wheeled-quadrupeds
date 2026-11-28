#!/usr/bin/env bash
# Local chain (29 Nov): after chain11, the team's official eval script on the default LINEAR leg law for p2 @2160 and
# for the command-correction file cm2 (the nested quoting of chain11's step 3 never started it).
#  -> tools/lin_p2.txt, tools/lin_cm2.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 360); do grep -qa "EGJ_DONE" egj_cg.txt 2>/dev/null && break; sleep 20; done
sleep 20; waitfree
scp -q $K mars_lin.sh mars@10.61.0.192:claude_stab/tools/lin.sh || exit 1
bash mars_cmd.sh 'cd claude_stab; tmux new-session -d -s claude_ln -c $PWD "bash tools/lin.sh p2=pkg_p2_2160_c70 cm2=pkg_ps_cm2"' || exit 1
sleep 45; waitfree
for L in lin_p2 lin_cm2; do bash mars_cmd.sh "cat claude_stab/speed/$L.txt" > $L.txt 2>&1; echo "== $L"; grep -a "/93\|fails:\|rror\|missing\|LIN_" $L.txt | cut -c1-220; done
echo CHAIN12_DONE
