#!/usr/bin/env bash
# Laptop: replace the queued dscreen with one ordered chain on Mars (after ROUGHSCR_EXIT), 18 jobs, seeds 0-11, W34:
#   A. blocks 10 cm at commands 3 / 4 / 5 for m34, m35 @6500, rt3q10, rt3d10, rt3d15, rt3d20  (team lead's target: mean >= 3)
#   B. rt3d10 / rt3d15 / rt3d20 on un2c7, un4c7, un6c7, un8c7, blk5c7, blocks10, dash0, slope15, pl10u4
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" zero5.py $M:claude_stab/obj5/
cat > /tmp/screens2.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until grep -q ROUGHSCR_EXIT roughscr.log 2>/dev/null; do sleep 30; done
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > screens2.log
Z5_CELLS=blk10c3,blk10c4,blk10c5 $PY -W ignore zero5.py run bc_m34=$H/ckpt/pkg_m34_6399f bc_m35=$H/ckpt/pkg_m35_6500 bc_rt3q10=$H/ckpt/pkg_rt3q10 bc_rt3d10=$H/ckpt/pkg_rt3d10 bc_rt3d15=$H/ckpt/pkg_rt3d15 bc_rt3d20=$H/ckpt/pkg_rt3d20 0-11 34 >> screens2.log 2>&1
echo SCREEN_A_DONE >> screens2.log
Z5_CELLS=un2c7,un4c7,un6c7,un8c7,blk5c7,blocks10,dash0,slope15,pl10u4 $PY -W ignore zero5.py run da_rt3d10=$H/ckpt/pkg_rt3d10 da_rt3d15=$H/ckpt/pkg_rt3d15 da_rt3d20=$H/ckpt/pkg_rt3d20 0-11 34 >> screens2.log 2>&1
echo SCREENS2_EXIT >> screens2.log
df -Pm / | tail -1 >> screens2.log
EOF
scp -q -i "$K" /tmp/screens2.sh $M:claude_stab/obj5/screens2.sh
ssh -T -i "$K" $M "tmux kill-session -t claude_dscreen 2>/dev/null; tmux new -d -s claude_screens2 'bash \$HOME/claude_stab/obj5/screens2.sh'; tmux ls | grep claude; date +%H:%M; tail -c 150 claude_stab/obj5/m35_c6699.log; cat claude_stab/obj5/roughscr.log 2>/dev/null | tail -2"
