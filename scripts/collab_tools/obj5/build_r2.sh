#!/usr/bin/env bash
# Laptop: stronger rough-ground speed-estimate bias (rt3r40 / rt3r60 = rb 4.0 / 6.0), same stack as rt3r25; upload and
# screen on Mars beside the m36 smoke: W34, seeds 0-11, un2c7, un4c7, un6c7, un8c7, blk5c7, blocks10, dash0, slope15,
# pl10u4, pl10 (rt3r25 too, for the cells it lacks).
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
mk() { n=$1; rb=$2
  mkdir -p pk/t_${n}_1 pk/t_${n}_2 pk/t_${n}_3 pk/t_${n}_4 pk/t_${n}_5 pk/$n
  cp pk/x6k3/deploy.yaml pk/$n/
  "$PY" -W ignore rbias.py pk/x5500/final.pt pk/t_${n}_1/final.pt "b=3.5,s=0.10:0.24,c=3.0:4.0,rb=$rb,qw=1.0" | tail -1
  "$PY" -W ignore x6qteach.py pk/t_${n}_1/final.pt pk/id/final.pt pk/t_${n}_2/final.pt 3 1.0 3.0 2.0 | tail -1
  "$PY" -W ignore kcap.py pk/t_${n}_2/final.pt pk/t_${n}_3/final.pt 0.90 0 rear 0.90 27 99 | tail -1
  "$PY" -W ignore kret.py pk/t_${n}_3/final.pt pk/t_${n}_4/final.pt 0.12 | tail -1
  "$PY" -W ignore joff.py pk/t_${n}_4/final.pt pk/t_${n}_5/final.pt "9:0.03,13:0.03" | tail -1
  "$PY" -W ignore kfront.py pk/t_${n}_5/final.pt pk/$n/final.pt 0.08 | tail -1
  ssh -i "$K" $M "mkdir -p claude_stab/ckpt/pkg_$n"
  scp -q -i "$K" pk/$n/final.pt pk/$n/deploy.yaml $M:claude_stab/ckpt/pkg_$n/
}
mk rt3r40 4.0
mk rt3r60 6.0
scp -q -i "$K" zero5.py $M:claude_stab/obj5/
cat > /tmp/r2screen.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5; C=$H/ckpt
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=16 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > r2screen.log
Z5_CELLS=un2c7,un4c7,un6c7,un8c7,blk5c7,blocks10,dash0,slope15,pl10u4,pl10 $PY -W ignore zero5.py run rs_rt3r40=$C/pkg_rt3r40 rs_rt3r60=$C/pkg_rt3r60 rs_rt3r25=$C/pkg_rt3r25 0-11 34 >> r2screen.log 2>&1
echo R2SCREEN_EXIT >> r2screen.log
df -Pm / | tail -1 >> r2screen.log
EOF
scp -q -i "$K" /tmp/r2screen.sh $M:claude_stab/obj5/r2screen.sh
ssh -T -i "$K" $M "tmux new -d -s claude_r2screen 'bash \$HOME/claude_stab/obj5/r2screen.sh'; tmux ls | grep claude"
