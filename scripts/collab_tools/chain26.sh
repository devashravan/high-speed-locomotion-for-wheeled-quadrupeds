#!/usr/bin/env bash
# Local chain (29 Nov, NO training; the team lead: "Test gated teacher"; Codex 183 R3). Teacher b4 on p2 @2160 with the
# SHAKE GATE (pwrap key qg, rad/s): the whole correction fades out when the largest |roll rate| + |pitch rate| over
# the six stored frames goes from qg to 1.25 qg.
#  1. dash, 12 paired seeds, 0 / 30 ms, plateau: which thresholds leave the flat sprint alone (b4: 6.154 / 6.244)?
#     -> tools/ps_qg.txt, qg_dash.txt
#  2. 10 cm blocks, top command, 100 m, 12 noise seeds, first-contact forensics for every threshold and for b4 without
#     the gate (p2: 0 of 12 with a contact, min 178 mm; s3a @2269: 3 of 12, 147 mm)   -> tools/s4_blk_qg.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile pwrap.py ps_table.py s4_coll.py || exit 1
waitfree
B="kff=0,gate=5:6,wg=30:36,kfr=0.12,fc=-0.025"
QS="1.5 2 2.5 3 4 6"
scp -q $K mars_psearch.sh pwrap.py mars_mkt.sh s4_coll.py patch_sub.py mars@10.61.0.192:claude_stab/tools/ || exit 1
V=""; for q in $QS; do V="$V q${q/./}@$B,qg=$q"; done
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && df -Pm / | awk 'NR==2 {print \"mars free MB\", \$4}' && mv tools/mars_psearch.sh tools/psearch.sh && mv tools/mars_mkt.sh tools/mkt.sh && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh qg $V\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_qg.txt" > ps_qg.txt 2>&1
python ps_table.py ps_qg.txt | tee qg_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_qg.txt | head -3
# 2. blocks forensics: build the gated teachers as packages, then 12 seeds each
R="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
A="--distance 100 --terrain blocks --terrain-height 0.10"
MK=""; RUN=""
for q in $QS; do n=tq${q/./}; MK="$MK bash tools/mkt.sh $n pkg_p2_2160_c70 '$B,qg=$q' | tail -1;"; RUN="$RUN $R speed/s4_o qg${q/./}_blocks=\\\$PWD/ckpt/pkg_ps_$n/model_jit.pt >> speed/s4_blk_qg.txt 2>&1; rm -rf speed/s4_o;"; done
RUN="$RUN $R speed/s4_o b4_blocks=\\\$PWD/ckpt/pkg_ps_tb4/model_jit.pt >> speed/s4_blk_qg.txt 2>&1; rm -rf speed/s4_o;"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] || { echo disk low; exit 1; }; $MK cp rith/scripts/eval_scenario_dhav1w.py rith/scripts/eval_scenario_dhav1w_sub.py && ~/venvs/dhav/bin/python tools/patch_sub.py rith/scripts/eval_scenario_dhav1w_sub.py > /dev/null && ~/venvs/dhav/bin/python -m py_compile rith/scripts/eval_scenario_dhav1w_sub.py || exit 1; rm -rf speed/s4_o; : > speed/s4_blk_qg.txt; tmux new-session -d -s claude_s4 \"export XT_S4_LAG=0 XT_S4_CMD=max XT_LEG_BRAKE=plateau XT_S4_ARGS='$A'; $RUN\"" || exit 1
sleep 30; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/s4_blk_qg.txt" > s4_blk_qg.txt 2>&1
grep -a "^== \|seed \|Traceback\|rror" s4_blk_qg.txt | cut -c1-230
echo CHAIN26_DONE
