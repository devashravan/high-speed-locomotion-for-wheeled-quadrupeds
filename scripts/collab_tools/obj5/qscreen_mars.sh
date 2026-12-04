#!/usr/bin/env bash
# Laptop: upload rt3q05 / rt3q10 (rt3s35 + proportional shake rule, kq 0.5 / 1.0) and run the paired 12-seed screen on Mars:
#   blocks10, dash0 at W 35 / 34 / 33; un2c7, un4c7, un6c7, blk5c7, slope15, slope25, pl10u4 at W34.
#   Reference = rt3s35 (sl_rt3s35: blocks10 / dash0 / slopes at W35-33; pl_rt3s35: rough / payload at W34). Same seeds 0-11.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
for a in rt3q05 rt3q10; do
  ssh -i "$K" $M "mkdir -p claude_stab/ckpt/pkg_$a"
  scp -q -i "$K" pk/$a/final.pt pk/$a/deploy.yaml $M:claude_stab/ckpt/pkg_$a/
done
cat > /tmp/qscreen.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > qscreen.log
Z5_CELLS=blocks10,dash0 $PY -W ignore zero5.py run qa_rt3q05=$H/ckpt/pkg_rt3q05 qa_rt3q10=$H/ckpt/pkg_rt3q10 0-11 35,34,33 >> qscreen.log 2>&1
Z5_CELLS=un2c7,un4c7,un6c7,blk5c7,slope15,slope25,pl10u4 $PY -W ignore zero5.py run qb_rt3q05=$H/ckpt/pkg_rt3q05 qb_rt3q10=$H/ckpt/pkg_rt3q10 0-11 34 >> qscreen.log 2>&1
echo QSCREEN_EXIT >> qscreen.log
df -Pm / | tail -1 >> qscreen.log
EOF
scp -q -i "$K" /tmp/qscreen.sh $M:claude_stab/obj5/qscreen.sh
ssh -i "$K" $M "tmux new -d -s claude_qscreen 'bash \$HOME/claude_stab/obj5/qscreen.sh'; tmux ls | grep claude"
