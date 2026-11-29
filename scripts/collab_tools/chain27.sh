#!/usr/bin/env bash
# Local chain (29 Nov, NO training; gated teacher, second pass). chain26: the shake gate at >= 3 rad/s keeps the flat
# dash (6.154-6.161), but 12 block seeds give no dose response (contacts 3 / 1 / 0 / 1 / 0 / 4 for qg 1.5 ... 6, b4 2,
# p2 0). More samples:
#  1. 10 cm blocks, top command, noise seeds 12-35 (two batches of 12) for p2, b4, qg 4, qg 2.5 -> tools/s4_blk_qg2.txt
#  2. obstacle group x seeds 0 1 2, plateau (p2 53 of 54), for qg 4 / qg 2.5 / b4            -> tools/egj_qg.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
R="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
A="--distance 100 --terrain blocks --terrain-height 0.10"
RUN=""
for S in "12 13 14 15 16 17 18 19 20 21 22 23" "24 25 26 27 28 29 30 31 32 33 34 35"; do
  for V in p2=pkg_p2_2160_c70 b4=pkg_ps_tb4 qg4=pkg_ps_tq4 qg25=pkg_ps_tq25; do
    RUN="$RUN XT_S4_SEEDS='$S' $R speed/s4_o ${V%%=*}_blocks=\\\$PWD/ckpt/${V#*=}/model_jit.pt >> speed/s4_blk_qg2.txt 2>&1; rm -rf speed/s4_o;"
  done
done
XT_HOST=mars bash mars_cmd.sh "cd claude_stab; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] || { echo disk low; exit 1; }; rm -rf speed/s4_o; : > speed/s4_blk_qg2.txt; tmux new-session -d -s claude_s4 \"export XT_S4_LAG=0 XT_S4_CMD=max XT_LEG_BRAKE=plateau XT_S4_ARGS='$A'; $RUN XT_SEEDS='0 1 2' bash tools/egj.sh qg qg4=pkg_ps_tq4 qg25=pkg_ps_tq25 b4=pkg_ps_tb4\"" || exit 1
sleep 30; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/s4_blk_qg2.txt" > s4_blk_qg2.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_qg.txt" > egj_qg.txt 2>&1
grep -a "^== \|Traceback\|rror" s4_blk_qg2.txt | cut -c1-200
grep -a "measured\|FAIL" egj_qg.txt | cut -c1-150
echo CHAIN27_DONE
