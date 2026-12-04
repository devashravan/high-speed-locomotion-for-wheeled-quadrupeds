#!/usr/bin/env bash
# Laptop: smoke the m36 draft on Mars (no training launch): from m35 @6698, teacher rt3q10, all unloaded rough rows to the
# teacher, rough-row copy weight 0.002 above command 3, rough cohort top commands 3.5-5.0, no pin.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" patch_m36.py patch_m36b.py m36_setup.sh $M:claude_stab/obj5/
cat > /tmp/m36smoke.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; cd $H/m16p
mkdir -p checkpoints/m35
cp -n logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_14-04-00_m35/model_6698.pt checkpoints/m35/model_6698.pt
md5sum logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_14-04-00_m35/model_6698.pt checkpoints/m35/model_6698.pt
bash $H/obj5/m36_setup.sh smoke m36 checkpoints/m35/model_6698.pt $H/ckpt/pkg_rt3q10/final.pt "random_rough:19,obstacles:19" "0.002,3.0" "" "3.5,5.0" 400 > $H/obj5/m36smoke_out.txt 2>&1
echo M36SMOKE_DONE >> $H/obj5/m36smoke_out.txt
EOF
scp -q -i "$K" /tmp/m36smoke.sh $M:claude_stab/obj5/m36smoke.sh
ssh -T -i "$K" $M "tmux new -d -s claude_m36smk 'bash \$HOME/claude_stab/obj5/m36smoke.sh'; tmux ls | grep claude"
