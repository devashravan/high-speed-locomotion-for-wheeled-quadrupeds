#!/usr/bin/env bash
# Laptop: launch m31 on Mars (start m26 @6000, teacher rt03, gap floors at rt03's 12-seed minima), then queue the
# +100 check (dash / push / brake W34-33, dash W28, cmd 3-6 W34 / 28, 8 jobs during training) and the full eval chain.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
python - <<'EOF'
import os
H = r"D:\inter iit\collab\obj5"
for src, dst in (("m30_eval.sh", "m31_eval.sh"), ("m30_check100.sh", "m31_check100.sh")):
    s = open(os.path.join(H, src), encoding="utf-8").read()
    s = s.replace("M30_EVAL_EXIT", "M31_EVAL_EXIT").replace("M30_C100_EXIT", "M31_C100_EXIT").replace("m30", "m31")
    open(os.path.join(H, dst), "w", encoding="utf-8", newline="\n").write(s)
print("eval scripts written")
EOF
scp -q -i "$K" m31_eval.sh m31_check100.sh patch_m31.py m31_setup.sh $M:claude_stab/obj5/
ssh -i "$K" $M "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -Pm / | tail -1; tmux ls | grep claude"
ssh -i "$K" $M "bash claude_stab/obj5/m31_setup.sh go checkpoints/m26/model_6000.pt \$HOME/claude_stab/obj5/pk/rt03/final.pt '0.288,0.279,0.254,0.210,0.218,0.02,2.0' 400 2>&1 | tail -3"
ssh -i "$K" $M "tmux new -d -s claude_m31c100 'bash \$HOME/claude_stab/obj5/m31_check100.sh'; tmux new -d -s claude_m31eval 'bash \$HOME/claude_stab/obj5/m31_eval.sh'; sleep 100; tmux ls | grep claude; tail -c 3000 claude_stab/m16p/m31.log | tr '\r' '\n' | grep -a 'Learning iteration\|ETA\|Error\|Traceback' | tail -3; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader"
