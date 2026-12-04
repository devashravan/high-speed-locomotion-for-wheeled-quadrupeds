#!/usr/bin/env bash
# Laptop: upload zero5.py (named-only severity cells) and queue the terrain-severity sweep on Mars after the slope screen:
# un2c7 / un4c7 / un6c7 (uneven 2 / 4 / 6 cm, command 7, 60 m) and blk5c7 (5 cm blocks, command 7, 100 m), W34, 12 seeds,
# models m34 @6399, m26 @6000, X6 k3. Labels sv_m34, sv_m26, sv_x6.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "mkdir -p claude_stab/ckpt/pkg_m34_6399f"
scp -q -i "$K" pk/m34_6399/final.pt pk/m34_6399/deploy.yaml $M:claude_stab/ckpt/pkg_m34_6399f/
scp -q -i "$K" zero5.py $M:claude_stab/obj5/
cat > /tmp/sev_sweep.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until grep -q SLSCREEN_EXIT slscreen.log 2>/dev/null; do sleep 30; done
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > sevsweep.log
Z5_CELLS=un2c7,un4c7,un6c7,blk5c7 $PY -W ignore zero5.py run sv_m34=$H/ckpt/pkg_m34_6399f sv_m26=$H/ckpt/pkg_m26_6000 sv_x6=$H/ckpt/pkg_x6k3 0-11 34 >> sevsweep.log 2>&1
echo SEVSWEEP_EXIT >> sevsweep.log
EOF
scp -q -i "$K" /tmp/sev_sweep.sh $M:claude_stab/obj5/sev_sweep.sh
ssh -i "$K" $M "tmux new -d -s claude_sevsweep 'bash \$HOME/claude_stab/obj5/sev_sweep.sh'; tmux ls | grep claude; grep -a 'start\|EXIT' claude_stab/obj5/slscreen.log"
