#!/usr/bin/env bash
# Laptop: upload X6 + wheel cap + knee cap (pk/xr119) to Mars, run the full zero5 battery (W 35 / 34 / 33, 12 seeds, all
# cells), dash at W 30 / 28 / 26 and cmd 2-6 at W 28, 10 jobs (m30 training runs alongside). Label xr119b.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "mkdir -p claude_stab/ckpt/pkg_xr119"
scp -q -i "$K" pk/xr119/final.pt pk/xr119/deploy.yaml $M:claude_stab/ckpt/pkg_xr119/
cat > /tmp/xr119_run.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=10 MUJOCO_GL=egl PYTHONUTF8=1
P=$H/ckpt/pkg_xr119
echo "start $(date +%H:%M)" > xr119b.log
$PY -W ignore zero5.py run xr119b=$P 0-11 35,34,33 >> xr119b.log 2>&1
cp zero5_xr119b.json zero5_xr119b_band.json
Z5_CELLS=dash0 $PY -W ignore zero5.py run xr119b=$P 0-11 30,28,26 >> xr119b.log 2>&1
cp zero5_xr119b.json zero5_xr119b_low.json
Z5_CELLS=cmd2,cmd3,cmd4,cmd5,cmd6 $PY -W ignore zero5.py run xr119b=$P 0-11 28 >> xr119b.log 2>&1
cp zero5_xr119b.json zero5_xr119b_trk.json
$PY -c "import json; json.dump(sum((json.load(open('zero5_xr119b_' + p + '.json')) for p in ('band', 'low', 'trk')), []), open('zero5_xr119b.json', 'w'))"
echo XR119_EXIT >> xr119b.log
df -Pm / | tail -1 >> xr119b.log
EOF
scp -q -i "$K" /tmp/xr119_run.sh $M:claude_stab/obj5/xr119_run.sh
ssh -i "$K" $M "tmux new -d -s claude_xr119 'bash \$HOME/claude_stab/obj5/xr119_run.sh'; sleep 2; tmux ls | grep claude; df -Pm / | tail -1"
