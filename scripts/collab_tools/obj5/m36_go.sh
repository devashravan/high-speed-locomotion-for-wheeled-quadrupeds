#!/usr/bin/env bash
# Laptop: launch m36 on Mars (team lead 4 Dec: "keep working" after setting the rough mean-speed targets; Codex 257: go to
# +100 with rt3r25, reserve the rest). 100 updates from m35 @6698; teacher rt3r25; all unloaded rough rows to the teacher;
# obstacle tiles released (copy x0.002 above command 3); rough cohort commands 3.5-7. Also the reference cell blk10c4 W34
# for m35 @6698 (Codex 257).
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
sed -i 's/run b un2c7,un4c7,un6c7,un8c7,blk5c7,/run b un2c7,un4c7,un6c7,un8c7,blk5c7,blk10c4,/' m36_check.sh
scp -q -i "$K" patch_m35.py patch_m36.py patch_m36b.py m36_setup.sh m36_check.sh zero5.py $M:claude_stab/obj5/
cat > /tmp/m36go.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab
df -Pm / | tail -1
bash $H/obj5/m36_setup.sh go m36 checkpoints/m35/model_6698.pt $H/ckpt/pkg_rt3r25/final.pt "random_rough:19,obstacles:19" "0.002,3.0" "" "3.5,7.0" 100 "obstacles:0:19" 2>&1 | grep -v "^[<>]\|^---" | tail -14
sleep 3; tmux ls | grep claude
cd $H/obj5
tmux new -d -s claude_ref6698 "PY=\$HOME/venvs/dhav/bin/python; export Z5_PY=\$PY Z5_EV=$H/rith_slope Z5_JOBS=8 MUJOCO_GL=egl PYTHONUTF8=1; Z5_CELLS=blk10c4 \$PY -W ignore zero5.py run ref_m35_6698=$H/ckpt/pkg_m35_6698 0-11 34 > ref6698.log 2>&1; echo REF_EXIT >> ref6698.log"
tmux new -d -s claude_m36chk "cd $H/obj5; bash m36_check.sh 6797"
tmux ls | grep claude
EOF
scp -q -i "$K" /tmp/m36go.sh $M:claude_stab/obj5/m36go.sh
ssh -T -i "$K" $M "bash \$HOME/claude_stab/obj5/m36go.sh"
