#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" mars_terrain_probe2.py $M:claude_stab/obj5/
cat > /tmp/tprobe2.sh <<'EOF'
#!/usr/bin/env bash
R=$HOME/claude_stab/m16p; PY=$HOME/venvs/dhav/bin/python
cd $R
set -a; source train/stages/m34.env; set +a
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl timeout 2400 $PY -W ignore $HOME/claude_stab/obj5/mars_terrain_probe2.py "$STAGE_TASK" > $HOME/claude_stab/obj5/tprobe2.txt 2>&1
echo "TPROBE2_EXIT $?" >> $HOME/claude_stab/obj5/tprobe2.txt
EOF
scp -q -i "$K" /tmp/tprobe2.sh $M:claude_stab/obj5/tprobe2.sh
ssh -i "$K" $M "bash \$HOME/claude_stab/obj5/tprobe2.sh; tail -2 \$HOME/claude_stab/obj5/tprobe2.txt"
scp -q -i "$K" $M:claude_stab/obj5/tprobe2.txt .
