#!/usr/bin/env bash
# Laptop: upload rt3d10 / rt3d15 / rt3d20 (rt3q10 + base shake view capped at Qref(v), kq 1.0 / 1.5 / 2.0) and screen them on
# Mars after the rough screen (waits for ROUGHSCR_EXIT), seeds 0-11:
#   W34: un2c7, un4c7, un6c7, un8c7, blk5c7, dash0, slope15, pl10u4;   W35 / 34 / 33: blocks10
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
for a in rt3d10 rt3d15 rt3d20; do
  ssh -i "$K" $M "mkdir -p claude_stab/ckpt/pkg_$a"
  scp -q -i "$K" pk/$a/final.pt pk/$a/deploy.yaml $M:claude_stab/ckpt/pkg_$a/
done
scp -q -i "$K" zero5.py $M:claude_stab/obj5/
cat > /tmp/dscreen.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until grep -q ROUGHSCR_EXIT roughscr.log 2>/dev/null; do sleep 30; done
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > dscreen.log
Z5_CELLS=un2c7,un4c7,un6c7,un8c7,blk5c7,dash0,slope15,pl10u4 $PY -W ignore zero5.py run da_rt3d10=$H/ckpt/pkg_rt3d10 da_rt3d15=$H/ckpt/pkg_rt3d15 da_rt3d20=$H/ckpt/pkg_rt3d20 0-11 34 >> dscreen.log 2>&1
Z5_CELLS=blocks10 $PY -W ignore zero5.py run db_rt3d10=$H/ckpt/pkg_rt3d10 db_rt3d15=$H/ckpt/pkg_rt3d15 db_rt3d20=$H/ckpt/pkg_rt3d20 0-11 35,34,33 >> dscreen.log 2>&1
echo DSCREEN_EXIT >> dscreen.log
df -Pm / | tail -1 >> dscreen.log
EOF
scp -q -i "$K" /tmp/dscreen.sh $M:claude_stab/obj5/dscreen.sh
ssh -T -i "$K" $M "tmux new -d -s claude_dscreen 'bash \$HOME/claude_stab/obj5/dscreen.sh'; tmux ls | grep claude; date +%H:%M; tail -c 200 claude_stab/obj5/m35_c6600.log; tr '\r' '\n' < claude_stab/m16p/m35.log | grep -a 'TRAIN_EXIT\|Learning iteration' | tail -1"
