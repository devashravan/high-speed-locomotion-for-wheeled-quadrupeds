#!/usr/bin/env bash
# Laptop: upload rt03 (r10w90t27 + rear thighs +0.03 rad) and queue its full zero5 battery on Mars after the m30 eval
# chain (W 35 / 34 / 33 all cells, dash W 30 / 28 / 26, cmd 2-6 W 28, 12 seeds, 18 jobs). Label rt03b.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "mkdir -p claude_stab/ckpt/pkg_rt03 claude_stab/obj5/pk/rt03"
scp -q -i "$K" pk/rt03/final.pt pk/rt03/deploy.yaml $M:claude_stab/ckpt/pkg_rt03/
scp -q -i "$K" pk/rt03/final.pt $M:claude_stab/obj5/pk/rt03/
cat > /tmp/rt03_run.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until grep -q M30_EVAL_EXIT m30_eval.log 2>/dev/null; do sleep 30; done
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
P=$H/ckpt/pkg_rt03
echo "start $(date +%H:%M)" > rt03b.log
$PY -W ignore zero5.py run rt03b=$P 0-11 35,34,33 >> rt03b.log 2>&1
cp zero5_rt03b.json zero5_rt03b_band.json
Z5_CELLS=dash0 $PY -W ignore zero5.py run rt03b=$P 0-11 30,28,26 >> rt03b.log 2>&1
cp zero5_rt03b.json zero5_rt03b_low.json
Z5_CELLS=cmd2,cmd3,cmd4,cmd5,cmd6,dash10 $PY -W ignore zero5.py run rt03b=$P 0-11 28,34 >> rt03b.log 2>&1
cp zero5_rt03b.json zero5_rt03b_trk.json
$PY -c "import json; json.dump(sum((json.load(open('zero5_rt03b_' + p + '.json')) for p in ('band', 'low', 'trk')), []), open('zero5_rt03b.json', 'w'))"
echo RT03_EXIT >> rt03b.log
df -Pm / | tail -1 >> rt03b.log
EOF
scp -q -i "$K" /tmp/rt03_run.sh $M:claude_stab/obj5/rt03_run.sh
ssh -i "$K" $M "tmux new -d -s claude_rt03 'bash \$HOME/claude_stab/obj5/rt03_run.sh'; sleep 1; tmux ls | grep claude"
