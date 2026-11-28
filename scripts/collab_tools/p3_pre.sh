#!/usr/bin/env bash
# Local: state of Mars before the tracking run p3 (nothing of mine running, disk, no old *_p3 run dir, teacher and
# parent present), then the smoke test of d5_run_p3.sh.  -> tools/p3_pre.txt, tools/d5_smoke_p3.txt
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; tmux ls 2>/dev/null | grep "^claude_" ; echo "tmux_mine_end"; pgrep -fc "eval_(scenario|policy)_dhav1w[.]py"; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; free -g | awk "NR==2 {print \$7 \" GB RAM available\"}"; ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p3 2>/dev/null; echo "p3_dirs_end"; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p2/; ls -la ckpt/pkg_ps_cm2/model_jit.pt; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader' > p3_pre.txt 2>&1
cat p3_pre.txt
bash d5_run_p3.sh smoke
echo P3_PRE_DONE
