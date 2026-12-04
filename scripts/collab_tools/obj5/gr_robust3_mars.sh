#!/usr/bin/env bash
# Laptop (gait research, own data): the teammate's flying trot (Robust3) under the NEW wheel limit, flat dash at command 7
# and 7.5: dash0 / dash20 at W 35 / 34 / 33, seeds 0-11 (how leg-dominated is a 7.5 m/s gait when the wheel is capped?).
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
cat > /tmp/grrb.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=12 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > grrb.log
Z5_CELLS=dash0,dash20 $PY -W ignore zero5.py run gr_robust3=$H/ckpt/hb_robust3 0-11 35,34,33,40 >> grrb.log 2>&1
echo GRRB_EXIT >> grrb.log
EOF
scp -q -i "$K" /tmp/grrb.sh $M:claude_stab/obj5/grrb.sh
ssh -T -i "$K" $M "tmux new -d -s claude_grrobust 'bash \$HOME/claude_stab/obj5/grrb.sh'; tmux ls | grep claude"
scp -q -i "$K" $M:claude_stab/obj5/zero5_sp_m36b.json .
ls -la zero5_sp_m36b.json
