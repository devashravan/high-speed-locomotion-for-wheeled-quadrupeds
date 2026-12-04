#!/usr/bin/env bash
# Laptop: upload rt3x / rt3s35 / rt3s25 and queue a 12-seed zero5 screen on Mars after the m34 eval chain:
# slope15, slope25, blocks10, dash0, push at W 35 / 34 / 33 (18 jobs). Labels sl_rt3x, sl_rt3s35, sl_rt3s25.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
for a in rt3x rt3s35 rt3s25; do
  ssh -i "$K" $M "mkdir -p claude_stab/ckpt/pkg_$a"
  scp -q -i "$K" pk/$a/final.pt pk/$a/deploy.yaml $M:claude_stab/ckpt/pkg_$a/
done
cat > /tmp/slope_screen.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until grep -q M34_EVAL_EXIT m34_eval.log 2>/dev/null; do sleep 30; done
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > slscreen.log
Z5_CELLS=slope15,slope25,blocks10,dash0,push $PY -W ignore zero5.py run sl_rt3x=$H/ckpt/pkg_rt3x sl_rt3s35=$H/ckpt/pkg_rt3s35 sl_rt3s25=$H/ckpt/pkg_rt3s25 0-11 35,34,33 >> slscreen.log 2>&1
echo SLSCREEN_EXIT >> slscreen.log
df -Pm / | tail -1 >> slscreen.log
EOF
scp -q -i "$K" /tmp/slope_screen.sh $M:claude_stab/obj5/slope_screen.sh
ssh -i "$K" $M "tmux new -d -s claude_slscreen 'bash \$HOME/claude_stab/obj5/slope_screen.sh'; tmux ls | grep claude; grep -a 'DONE\|EXIT' claude_stab/obj5/m34_eval.log"
