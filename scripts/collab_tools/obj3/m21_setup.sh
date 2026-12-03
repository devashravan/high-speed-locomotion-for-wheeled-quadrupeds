#!/usr/bin/env bash
# Training machine (autopilot 3 Dec): m21 = m20b recipe (from m18v @4724, smoothing labels on flat unloaded straight
# rows only, m18v elsewhere) with teacher = stance(rear +40 mm, zero command + wheels stopped) on top of the
# objective-2 smoothing teacher. Only difference to m20b: the stance. Purpose: does a trained student keep the
# standing-energy gain without the launch cost the bolt-on rule has (Codex 231)?
set -e
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python; cd $R
$PY -W ignore ~/claude_stab/obj3/stance.py checkpoints/teachers/smoothc06_for_m20.pt checkpoints/teachers/st40w3_smooth06_for_m21.pt 0 0 0.1 0 40 0 3
S=train/stages
sed -e 's#^STAGE_RUN_NAME="m20b"#STAGE_RUN_NAME="m21"#' -e 's#^export XT_D2_RUN="m20b"#export XT_D2_RUN="m21"#' \
    -e 's#teachers/smoothc06_for_m20.pt#teachers/st40w3_smooth06_for_m21.pt#' $S/m20b.env > $S/m21.env
echo '# m21 (3 Dec night, autopilot): m20b + objective-3 stance in the teacher (rear wheels +40 mm at zero command with wheels stopped)' >> $S/m21.env
diff $S/m20b.env $S/m21.env || true
df -Pm / | tail -1
tmux new -d -s claude_m21 "PYTHON=$PY bash train/run_stage.sh m21 > m21.log 2>&1; echo TRAIN_EXIT \$? >> m21.log"
sleep 90; tr '\r' '\n' < m21.log | grep -a "posture teacher\|ETA" | tail -2
