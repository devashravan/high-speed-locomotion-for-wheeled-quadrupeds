#!/usr/bin/env bash
# Laptop: m35 smoke again with the grid tile lookup (patch_m35.py fixed after Codex 255's tile-lookup warning).
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" patch_m35.py patch_m35b.py m35_setup.sh $M:claude_stab/obj5/
cat > /tmp/m35smoke2.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab
cp $H/obj5/m35smoke_out.txt $H/obj5/m35smoke_out_v1.txt
bash $H/obj5/m35_setup.sh smoke checkpoints/m34/model_6399.pt $H/ckpt/pkg_rt3q10/final.pt "random_rough:9,obstacles:8" 300 3.0 > $H/obj5/m35smoke_out.txt 2>&1
echo M35SMOKE_DONE >> $H/obj5/m35smoke_out.txt
EOF
scp -q -i "$K" /tmp/m35smoke2.sh $M:claude_stab/obj5/m35smoke2.sh
ssh -T -i "$K" $M "tmux new -d -s claude_m35smk2 'bash \$HOME/claude_stab/obj5/m35smoke2.sh'; tmux ls | grep claude"
