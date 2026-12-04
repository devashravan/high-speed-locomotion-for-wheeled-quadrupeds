#!/usr/bin/env bash
# Laptop: teacher rt3q10 vs m34 @6399 vs rt3s35 on mild rough at MID commands (m35 uses the teacher on mild rows from
# command 3): un4c4, un4c5, blk5c5 at W34, seeds 0-11.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" zero5.py $M:claude_stab/obj5/
cat > /tmp/midcmd.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > midcmd.log
Z5_CELLS=un4c4,un4c5,blk5c5 $PY -W ignore zero5.py run mc_rt3q10=$H/ckpt/pkg_rt3q10 mc_m34=$H/ckpt/pkg_m34_6399f mc_rt3s35=$H/ckpt/pkg_rt3s35 0-11 34 >> midcmd.log 2>&1
echo MIDCMD_EXIT >> midcmd.log
df -Pm / | tail -1 >> midcmd.log
EOF
scp -q -i "$K" /tmp/midcmd.sh $M:claude_stab/obj5/midcmd.sh
ssh -T -i "$K" $M "tmux new -d -s claude_midcmd 'bash \$HOME/claude_stab/obj5/midcmd.sh'; tmux ls | grep claude"
