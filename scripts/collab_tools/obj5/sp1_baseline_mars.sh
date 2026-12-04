#!/usr/bin/env bash
# Laptop (speed push step 1): paired baseline of m36b @6997 on Mars: dash0, dash20, drift20 at W 35 / 34 / 33,
# seeds 0-35 (36 per cell), 10 jobs. Label sp_m36b.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
"/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" -c "import ast,sys; ast.parse(open('zero5.py').read()); print('zero5 parses')"
scp -q -i "$K" zero5.py $M:claude_stab/obj5/
cat > /tmp/sp1.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=10 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > sp1.log
Z5_CELLS=dash0,dash20,drift20 $PY -W ignore zero5.py run sp_m36b=$H/ckpt/pkg_m36b_6997 0-35 35,34,33 >> sp1.log 2>&1
echo SP1_EXIT >> sp1.log
EOF
scp -q -i "$K" /tmp/sp1.sh $M:claude_stab/obj5/sp1.sh
ssh -T -i "$K" $M "tmux new -d -s claude_spone 'bash \$HOME/claude_stab/obj5/sp1.sh'; tmux ls | grep claude"
