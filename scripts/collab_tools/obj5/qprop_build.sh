#!/usr/bin/env bash
# Laptop: proportional quiet-ground candidates, upload, queue a 12-seed Mars screen after the severity sweep.
#   m26q / m34q   = qprop default (qs 1.0, q0 1.5, k 1.0, cf 3.0)
#   m34q2         = gentler (qs 1.0, q0 2.0, k 0.8, cf 3.0)
#   m34d          = de-trigger only (qs 1.0, k 0): what does the base do on rough ground with no command drop at all?
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { mkdir -p pk/$1; cp pk/m26/deploy.yaml pk/$1/; "$PY" -W ignore qprop.py $2 pk/$1/final.pt "$3"; }
mk m26q pk/m26/final.pt "qs=1.0,q0=1.5,k=1.0,cf=3.0"
mk m34q pk/m34_6399/final.pt "qs=1.0,q0=1.5,k=1.0,cf=3.0"
mk m34q2 pk/m34_6399/final.pt "qs=1.0,q0=2.0,k=0.8,cf=3.0"
mk m34d pk/m34_6399/final.pt "qs=1.0,k=0"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
for a in m26q m34q m34q2 m34d; do
  ssh -i "$K" $M "mkdir -p claude_stab/ckpt/pkg_$a"
  scp -q -i "$K" pk/$a/final.pt pk/$a/deploy.yaml $M:claude_stab/ckpt/pkg_$a/
done
cat > /tmp/qprop_screen.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until grep -q SEVSWEEP_EXIT sevsweep.log 2>/dev/null; do sleep 30; done
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > qpscreen.log
Z5_CELLS=blocks10,blk5c7,un4c7,slope15,slope25,dash0 $PY -W ignore zero5.py run qp_m26q=$H/ckpt/pkg_m26q qp_m34q=$H/ckpt/pkg_m34q qp_m34q2=$H/ckpt/pkg_m34q2 qp_m34d=$H/ckpt/pkg_m34d 0-11 34 >> qpscreen.log 2>&1
echo QPSCREEN_EXIT >> qpscreen.log
df -Pm / | tail -1 >> qpscreen.log
EOF
scp -q -i "$K" /tmp/qprop_screen.sh $M:claude_stab/obj5/qprop_screen.sh
ssh -i "$K" $M "tmux new -d -s claude_qpscreen 'bash \$HOME/claude_stab/obj5/qprop_screen.sh'; tmux ls | grep claude"
