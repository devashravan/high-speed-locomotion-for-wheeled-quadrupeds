#!/usr/bin/env bash
# Laptop: run mars_terrain_probe.py on Mars with the m34 stage env (CPU only, no GPU job), pull the table.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" mars_terrain_probe.py $M:claude_stab/obj5/
cat > /tmp/tprobe.sh <<'EOF'
#!/usr/bin/env bash
R=$HOME/claude_stab/m16p; PY=$HOME/venvs/dhav/bin/python
cd $R
grep -n "TASK" train/stages/m34.env | head -5
set -a; source train/stages/m34.env; set +a
T=$(grep -h "^STAGE_TASK=\|^TASK=" train/stages/m34.env | head -1 | cut -d= -f2 | tr -d '"')
[ -z "$T" ] && T=$(grep -h "TASK" train/run_stage.sh | grep -o "xTerra-[A-Za-z0-9-]*" | head -1)
echo "task=$T"
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl timeout 1500 $PY -W ignore $HOME/claude_stab/obj5/mars_terrain_probe.py "$T" > $HOME/claude_stab/obj5/tprobe.txt 2>&1
echo "TPROBE_EXIT $?" >> $HOME/claude_stab/obj5/tprobe.txt
EOF
scp -q -i "$K" /tmp/tprobe.sh $M:claude_stab/obj5/tprobe.sh
ssh -i "$K" $M "bash \$HOME/claude_stab/obj5/tprobe.sh; tail -3 \$HOME/claude_stab/obj5/tprobe.txt"
scp -q -i "$K" $M:claude_stab/obj5/tprobe.txt .
