#!/usr/bin/env bash
# Laptop: smoke the m36 launch configuration on Mars (no training launch): from m35 @6698, teacher rt3q10 on all unloaded
# rough rows, obstacle tiles (all rows) released to PPO above command 3 (copy weight 0.002), rough cohort commands 3.5-7.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" patch_m35.py patch_m36.py patch_m36b.py m36_setup.sh $M:claude_stab/obj5/
cat > /tmp/m36smoke2.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; cd $H/m16p
until grep -q RSCREEN_EXIT $H/obj5/rscreen.log 2>/dev/null; do sleep 20; done
bash $H/obj5/m36_setup.sh smoke m36 checkpoints/m35/model_6698.pt $H/ckpt/pkg_rt3q10/final.pt "random_rough:19,obstacles:19" "0.002,3.0" "" "3.5,7.0" 400 "obstacles:0:19" > $H/obj5/m36smoke2_out.txt 2>&1
echo M36SMOKE2_DONE >> $H/obj5/m36smoke2_out.txt
EOF
scp -q -i "$K" /tmp/m36smoke2.sh $M:claude_stab/obj5/m36smoke2.sh
ssh -T -i "$K" $M "tmux new -d -s claude_m36smk2 'bash \$HOME/claude_stab/obj5/m36smoke2.sh'; tmux ls | grep claude; tail -2 claude_stab/obj5/rscreen.log"
