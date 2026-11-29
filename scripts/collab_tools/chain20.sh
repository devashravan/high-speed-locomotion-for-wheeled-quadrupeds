#!/usr/bin/env bash
# Local chain (29 Nov, speed plan: TEACHER SEARCH round 4 + obstacles; NO training). Base p2 @2160.
# Round 3 (t3_dash.txt): legal q = rear fold 0.15 + fc -0.04: 6.109 / 6.258; legal u = 0.12 + fc -0.04 + rt 0.005:
# 6.111 / 6.204; near-miss w = 0.12 + fc -0.02: 6.156 / 6.244 with delayed gap 211.7 (floor 212.4), pitch -2.2.
#  1. fine grid between them, 12 paired seeds, 0 / 30 ms, plateau                  -> tools/ps_t4.txt, t4_dash.txt
#  2. obstacle group (18 cases x seeds 0 1 2, plateau) for teachers i, o, q, w      -> tools/egj_t.txt
#     (p2 itself: 18 / 17 / 18)
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile pwrap.py ps_table.py || exit 1
waitfree
G="kff=0,gate=5:6,wg=30:36"
scp -q $K mars_psearch.sh mars_mkt.sh mars_egj.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_psearch.sh tools/psearch.sh && mv tools/mars_mkt.sh tools/mkt.sh && mv tools/mars_egj.sh tools/egj.sh && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh t4 a4@$G,kfr=0.12,fc=-0.03 b4@$G,kfr=0.12,fc=-0.025 c4@$G,kfr=0.135,fc=-0.03 d4@$G,kfr=0.15,fc=-0.03 e4@$G,kfr=0.12,fc=-0.03,rt=0.005 f4@$G,kfr=0.12,fc=-0.025,ft=-0.005 g4@$G,kfr=0.135,fc=-0.035,rt=0.005 h4@$G,kfr=0.12,fc=-0.02,ft=-0.005\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_t4.txt" > ps_t4.txt 2>&1
python ps_table.py ps_t4.txt | tee t4_dash.txt
bash mars_cmd.sh "cd claude_stab && bash tools/mkt.sh ti pkg_p2_2160_c70 '$G,kfr=0.12,ft=-0.01,fc=-0.03' && bash tools/mkt.sh to pkg_p2_2160_c70 '$G,kfr=0.12,fc=-0.04' && bash tools/mkt.sh tq pkg_p2_2160_c70 '$G,kfr=0.15,fc=-0.04' && bash tools/mkt.sh tw pkg_p2_2160_c70 '$G,kfr=0.12,fc=-0.02'" | tail -1
bash mars_cmd.sh "cd claude_stab; tmux new-session -d -s claude_eg \"XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh t ti=pkg_ps_ti to=pkg_ps_to tq=pkg_ps_tq tw=pkg_ps_tw\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/egj_t.txt" > egj_t.txt 2>&1
grep -a "measured\|fails:\|EGJ_" egj_t.txt | cut -c1-160
echo CHAIN20_DONE
