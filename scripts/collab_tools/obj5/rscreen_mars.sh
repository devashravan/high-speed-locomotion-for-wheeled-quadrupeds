#!/usr/bin/env bash
# Laptop: upload rt3r075 / rt3r15 / rt3r25 (rough-ground speed-estimate bias) and screen on Mars, W34, seeds 0-11:
#   blocks10, blk5c7, un4c7, un8c7, dash0, slope15, blk10c4
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
for a in rt3r075 rt3r15 rt3r25; do
  ssh -i "$K" $M "mkdir -p claude_stab/ckpt/pkg_$a"
  scp -q -i "$K" pk/$a/final.pt pk/$a/deploy.yaml $M:claude_stab/ckpt/pkg_$a/
done
scp -q -i "$K" zero5.py $M:claude_stab/obj5/
cat > /tmp/rscreen.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5; C=$H/ckpt
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > rscreen.log
Z5_CELLS=blocks10,blk5c7,un4c7,un8c7,dash0,slope15,blk10c4 $PY -W ignore zero5.py run rs_rt3r075=$C/pkg_rt3r075 rs_rt3r15=$C/pkg_rt3r15 rs_rt3r25=$C/pkg_rt3r25 0-11 34 >> rscreen.log 2>&1
echo RSCREEN_EXIT >> rscreen.log
df -Pm / | tail -1 >> rscreen.log
EOF
scp -q -i "$K" /tmp/rscreen.sh $M:claude_stab/obj5/rscreen.sh
ssh -T -i "$K" $M "tmux new -d -s claude_rscreen 'bash \$HOME/claude_stab/obj5/rscreen.sh'; tmux ls | grep claude"
