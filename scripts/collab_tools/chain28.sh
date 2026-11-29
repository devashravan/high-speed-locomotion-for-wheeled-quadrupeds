#!/usr/bin/env bash
# Local chain (29 Nov, NO training; the team lead: "you haven't evaled all checkpoints or all teachers on the 54 obstacle
# cases"). Completes the picture for run s3a and the teacher family:
#  1. fetch s3a 2240 / 2260 from ub, dash-screen them (12 seeds, 0 / 30 ms)          -> tools/s3a_screen3.txt
#  2. obstacle group x seeds 0 1 2 (plateau) for the six s3a checkpoints not yet run: 2180 2190 2200 2220 2240 2260
#                                                                                     -> tools/egj_s3b.txt
#  3. obstacle group x seeds 0 1 2 for the teachers not yet run: u, e4, rear fold alone (r12), gate L = 3
#                                                                                     -> tools/egj_t2.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
RN=s3a
bash ub_s3_fetch.sh $RN 2240 2260 | tail -2 || exit 1
waitfree
cp es_$RN.txt es_${RN}_second.txt 2>/dev/null
XT_JOBS=13 bash e_screen.sh $RN 2240 2260 > /dev/null 2>&1
cat es_$RN.txt es_${RN}_over95.txt > ${RN}_screen3_raw.txt 2>/dev/null
python ps_table.py ${RN}_screen3_raw.txt | tee ${RN}_screen3.txt
waitfree
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
scp -q $K mars_mkt.sh mars@10.61.0.192:claude_stab/tools/mkt.sh || exit 1
P=""; for M in 2180 2190 2200 2220 2240 2260; do P="$P ${RN}_$M=pkg_${RN}_${M}_c70"; done
G="kff=0,gate=5:6,wg=30:36"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab; bash tools/mkt.sh tu pkg_p2_2160_c70 '$G,kfr=0.12,fc=-0.04,rt=0.005' | tail -1; bash tools/mkt.sh te4 pkg_p2_2160_c70 '$G,kfr=0.12,fc=-0.03,rt=0.005' | tail -1; bash tools/mkt.sh tr12 pkg_p2_2160_c70 '$G,kfr=0.12' | tail -1; bash tools/mkt.sh tq3 pkg_p2_2160_c70 '$G,kfr=0.12,fc=-0.025,qg=3' | tail -1; tmux new-session -d -s claude_eg \"XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh s3b $P; XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh t2 u=pkg_ps_tu e4=pkg_ps_te4 r12=pkg_ps_tr12 qg3=pkg_ps_tq3\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_s3b.txt" > egj_s3b.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_t2.txt" > egj_t2.txt 2>&1
grep -a "measured\|FAIL" egj_s3b.txt egj_t2.txt | cut -c1-150
echo CHAIN28_DONE
