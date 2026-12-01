#!/usr/bin/env bash
# the team lead 27 Nov: "leave the queue, switch back to mars". Cancel MY Slurm job on ub (10426 only), make Mars the active
# machine again, push the current tools to Mars and show what is running there.
cd "D:/inter iit/collab/tools"
XT_HOST=ub bash mars_cmd.sh 'scancel 10426; sleep 2; echo "jobs of this account on ub: $(squeue -h -u $(id -un) | wc -l)"; squeue -u $(id -un)'
echo mars > ACTIVE_HOST
bash mars_cmd.sh 'echo "active host: $(hostname)"'
bash push_tools.sh c2_go.sh c2_watch.sh b1_run.sh patch_objc1.py patch_objc2.py ow_sum.py offset_wrap.py c1_tb.py c1_tb_series.py > /dev/null
bash mars_cmd.sh 'cd claude_stab; free -g | sed -n 2p; df -h / | tail -1; nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader; echo "training processes (any user): $(pgrep -fc "train[.]py")"; echo "evaluators: $(pgrep -fc eval_scenario)"; tmux ls 2>/dev/null | grep claude; ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c2a; ls ckpt/ow_p1185_FX7g0.5'
