#!/usr/bin/env bash
# Laptop (autopilot): extended fresh-seed screen (seeds 12-35) for the clean-checkpoint decision: blocks10 at W35/34/33 and
# push at W34/33, for the given labels=pkg pairs (8 jobs). Usage: bash ext_mars.sh <tag> "lab=pkg lab=pkg ..."
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
TAG=$1; PAIRS=$2
cat > /tmp/ext_$TAG.sh <<EOF
#!/usr/bin/env bash
H=\$HOME/claude_stab; PY=\$HOME/venvs/dhav/bin/python; cd \$H/obj5
export Z5_PY=\$PY Z5_EV=\$H/rith_slope Z5_JOBS=8 MUJOCO_GL=egl PYTHONUTF8=1
echo "start \$(date +%H:%M)" > ext_$TAG.log
Z5_CELLS=blocks10,push \$PY -W ignore zero5.py run $PAIRS 12-35 35,34,33 >> ext_$TAG.log 2>&1
echo EXT_EXIT >> ext_$TAG.log
EOF
scp -q -i "$K" /tmp/ext_$TAG.sh $M:claude_stab/obj5/ext_$TAG.sh
ssh -T -i "$K" $M "tmux new -d -s claude_ext_$TAG 'bash \$HOME/claude_stab/obj5/ext_$TAG.sh'; tmux ls | grep claude"
