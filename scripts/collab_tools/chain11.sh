#!/usr/bin/env bash
# Local chain (29 Nov ~01:00; the team lead: "do the command correction and test that gate if safe"). NO training. PLATEAU
# braking = the evaluator as given, unless a line says otherwise. Base p2 @2160.
#   cm2  = command correction only (exists: ckpt/pkg_ps_cm2; full gate passed 28 Nov: 87 / 86 / 87, gap 180.9)
#   cg50 = command correction + Codex's front-knee guard, cap 0.5       cg70 = the same with cap 0.7
#  1. build cg50 / cg70 packages
#  2. 12-seed dash 0 / 30 ms + posture + duty, plateau: id, cm2, cg50, cg70          -> tools/ps_cg.txt, cg_dash.txt
#  3. the team's official eval script, LINEAR leg law (never run on p2): p2 and cm2  -> tools/lin_p2.txt, lin_cm2.txt
#  4. owed on cm2: braking from commands 2-5.5 (p2, cm2, cg50, cg70)                  -> tools/brake_cg.txt
#  5. owed on cm2: obstacle group, six seeds, plateau (cm2, cg50, cg70)              -> tools/egj_cg.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
C="cmap=1.5:0/2:0.10/2.5:0.22/3:0.57/3.5:0.63/4:0.49/4.5:0.31/5:0.12/5.5:0.10/6.2:0"
python -m py_compile pwrap.py ps_table.py || exit 1
waitfree
scp -q $K mars_mkt.sh mars_psearch.sh mars_egj.sh pwrap.py brake_test.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_mkt.sh tools/mkt.sh && mv tools/mars_psearch.sh tools/psearch.sh && mv tools/mars_egj.sh tools/egj.sh && bash tools/mkt.sh cg50 pkg_p2_2160_c70 '$C,pgf=0.5' && bash tools/mkt.sh cg70 pkg_p2_2160_c70 '$C,pgf=0.7'" | tail -2
bash mars_cmd.sh "cd claude_stab; ls ckpt/pkg_ps_cm2/model_jit.pt ckpt/pkg_ps_cg50/model_jit.pt ckpt/pkg_ps_cg70/model_jit.pt >/dev/null || exit 1; tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh cg id@ cm2@$C cg50@$C,pgf=0.5 cg70@$C,pgf=0.7\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_cg.txt" > ps_cg.txt 2>&1
echo "PLATEAU dash, 12 seeds"; python ps_table.py ps_cg.txt | tee cg_dash.txt
bash mars_cmd.sh "cd claude_stab; tmux new-session -d -s claude_ln -c \$PWD \"for V in p2=pkg_p2_2160_c70 cm2=pkg_ps_cm2; do L=lin_\${V%%=*}; LAW=linear bash tools/deva_sweep.sh \$L \$PWD/ckpt/\${V#*=}/model_jit.pt 13 > speed/\$L.log 2>&1; ~/venvs/dhav/bin/python tools/sweep93.py speed/deva_sweep \$L > speed/\$L.txt 2>&1; done\"" || exit 1
sleep 45; waitfree
for L in lin_p2 lin_cm2; do bash mars_cmd.sh "cat claude_stab/speed/$L.txt; tail -2 claude_stab/speed/$L.log" > $L.txt 2>&1; grep -a "/93\|fails:" $L.txt | cut -c1-220; done
bash p3_brake.sh cg p2_2160=pkg_p2_2160_c70 cm2=pkg_ps_cm2 cg50=pkg_ps_cg50 cg70=pkg_ps_cg70 > cg_brake.txt 2>&1; grep -a "^== \|falls [1-9]\|self [1-9]\|BK_" cg_brake.txt | cut -c1-200
bash mars_cmd.sh "cd claude_stab; tmux new-session -d -s claude_eg \"XT_LEG_BRAKE=plateau bash tools/egj.sh cg cm2=pkg_ps_cm2 cg50=pkg_ps_cg50 cg70=pkg_ps_cg70\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/egj_cg.txt" > egj_cg.txt 2>&1
grep -a "measured\|EGJ_" egj_cg.txt | cut -c1-100
echo CHAIN11_DONE
