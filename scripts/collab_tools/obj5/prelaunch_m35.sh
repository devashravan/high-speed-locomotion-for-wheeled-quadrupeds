#!/usr/bin/env bash
# Laptop: Codex 254 pre-launch screens on Mars (12 seeds, measured curve + mirrored braking):
#   A. rt3s35 severity sweep W34: un2c7, un4c7, un6c7, blk5c7 (admission gate: 0 fails, >= 3.2 on 4 cm, >= 2.7 on 5 cm)
#   B. payload W34: pl10, pl10f, pl10s, pl10u4 for m34 @6399, rt3s35, m26 @6000
#   C. dash20 at W34 and dash0 at W28 for rt3s35 (m34 has them in its battery)
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" zero5.py $M:claude_stab/obj5/
cat > /tmp/prelaunch.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > prelaunch.log
Z5_CELLS=un2c7,un4c7,un6c7,blk5c7,pl10,pl10f,pl10s,pl10u4,dash20 $PY -W ignore zero5.py run pl_rt3s35=$H/ckpt/pkg_rt3s35 0-11 34 >> prelaunch.log 2>&1
Z5_CELLS=pl10,pl10f,pl10s,pl10u4 $PY -W ignore zero5.py run pl_m34=$H/ckpt/pkg_m34_6399f pl_m26=$H/ckpt/pkg_m26_6000 0-11 34 >> prelaunch.log 2>&1
Z5_CELLS=dash0 $PY -W ignore zero5.py run pl28_rt3s35=$H/ckpt/pkg_rt3s35 0-11 28 >> prelaunch.log 2>&1
echo PRELAUNCH_EXIT >> prelaunch.log
df -Pm / | tail -1 >> prelaunch.log
EOF
scp -q -i "$K" /tmp/prelaunch.sh $M:claude_stab/obj5/prelaunch.sh
ssh -i "$K" $M "tmux new -d -s claude_prelaunch 'bash \$HOME/claude_stab/obj5/prelaunch.sh'; tmux ls | grep claude"
