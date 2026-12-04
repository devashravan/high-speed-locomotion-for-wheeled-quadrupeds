#!/usr/bin/env bash
# Laptop: one ordered Mars chain (the old one waited for a model_6699 that does not exist; the final m35 save is 6698).
#   A. blocks 10 cm at commands 3 / 4 / 5 (W34): m34, m35 @6500, rt3q10, rt3d10, rt3d15, rt3d20
#   R. uneven 8 cm at command 7 (W34): rt3q10, m35 @6500, m34, m26
#   B. rt3d10 / rt3d15 / rt3d20 on un2c7, un4c7, un6c7, un8c7, blk5c7, blocks10, dash0, slope15, pl10u4 (W34)
#   C. m35 @6698 gate battery (m35_check.sh 6698)
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" zero5.py m35_check.sh $M:claude_stab/obj5/
cat > /tmp/chain3.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > chain3.log
Z5_CELLS=blk10c3,blk10c4,blk10c5 $PY -W ignore zero5.py run bc_m34=$H/ckpt/pkg_m34_6399f bc_m35=$H/ckpt/pkg_m35_6500 bc_rt3q10=$H/ckpt/pkg_rt3q10 bc_rt3d10=$H/ckpt/pkg_rt3d10 bc_rt3d15=$H/ckpt/pkg_rt3d15 bc_rt3d20=$H/ckpt/pkg_rt3d20 0-11 34 >> chain3.log 2>&1
echo "A_DONE $(date +%H:%M)" >> chain3.log
Z5_CELLS=un8c7 $PY -W ignore zero5.py run r8_rt3q10=$H/ckpt/pkg_rt3q10 r8_m35=$H/ckpt/pkg_m35_6500 r8_m34=$H/ckpt/pkg_m34_6399f r8_m26=$H/ckpt/pkg_m26_6000 0-11 34 >> chain3.log 2>&1
echo "R_DONE $(date +%H:%M)" >> chain3.log
Z5_CELLS=un2c7,un4c7,un6c7,un8c7,blk5c7,blocks10,dash0,slope15,pl10u4 $PY -W ignore zero5.py run da_rt3d10=$H/ckpt/pkg_rt3d10 da_rt3d15=$H/ckpt/pkg_rt3d15 da_rt3d20=$H/ckpt/pkg_rt3d20 0-11 34 >> chain3.log 2>&1
echo "B_DONE $(date +%H:%M)" >> chain3.log
bash m35_check.sh 6698
echo "C_DONE $(date +%H:%M)" >> chain3.log
df -Pm / | tail -1 >> chain3.log
EOF
scp -q -i "$K" /tmp/chain3.sh $M:claude_stab/obj5/chain3.sh
ssh -T -i "$K" $M "for s in claude_m35chk claude_roughscr claude_screens2; do tmux kill-session -t \$s 2>/dev/null; done; sleep 2; pgrep -fa 'zero5.py' | grep -v pgrep | head -3; tmux new -d -s claude_chain3 'bash \$HOME/claude_stab/obj5/chain3.sh'; tmux ls | grep claude; free -g | head -2"
