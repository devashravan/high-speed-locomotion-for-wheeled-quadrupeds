#!/usr/bin/env bash
# Laptop: launch m35 on Mars (team lead's go 4 Dec ~14:05: "Launch, rough + obstacles").
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" patch_m35.py patch_m35b.py m35_setup.sh m35_check.sh zero5.py $M:claude_stab/obj5/
cat > /tmp/m35go.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab
df -Pm / | tail -1
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
bash $H/obj5/m35_setup.sh go checkpoints/m34/model_6399.pt $H/ckpt/pkg_rt3q10/final.pt "random_rough:9,obstacles:8" 300 3.0 2>&1 | grep -v "^[<>]\|^---" | tail -12
sleep 5; tmux ls | grep claude
EOF
scp -q -i "$K" /tmp/m35go.sh $M:claude_stab/obj5/m35go.sh
ssh -T -i "$K" $M "bash \$HOME/claude_stab/obj5/m35go.sh"
