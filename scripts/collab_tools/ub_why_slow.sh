#!/usr/bin/env bash
# Local: READ-ONLY. Was run s3a inside a Slurm job, what did the job get, and why is collection slower than on Mars?
# -> tools/ub_why_slow.txt
cd "D:/inter iit/collab/tools"
{
echo "=== ub: the job"
bash ub_cmd.sh 'cd $HOME/claude_stab; date -u +"%H:%M:%S UTC"; squeue -u $(id -un) -h -o "%.8i %.2t %.10M %b %C cpus"; sacct -j 10519 -X -n -o JobID,State,Elapsed,AllocTRES%60 2>&1 | head -3; scontrol show job 10519 2>/dev/null | grep -Eo "(NumCPUs|TRES|CpusPerTres|MinMemory[A-Za-z]*|Partition|QOS)=[^ ]*" | tr "\n" " "; echo; echo "--- hardware"; lscpu | grep -E "Model name|^CPU\(s\)|MHz|Thread" | sed "s/  */ /g"; nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader; echo "--- job output"; tail -6 slurm_10519.out | cut -c1-200; echo "--- last iteration"; grep -a "Learning iteration" s3a.log | tail -1; grep -a "Collection / learning\|Iteration time\|Time elapsed" s3a.log | tail -3; grep -a " exit [0-9]" s3a.log; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_s3a/ | tr "\n" " "; echo; echo "--- my training process (threads, cpu %, cpus it may use)"; P=$(pgrep -f "train[.]py.*s3a" | head -1); [ -n "$P" ] && { ps -o pid,nlwp,pcpu,rss,etime -p $P; grep Cpus_allowed_list /proc/$P/status; }'
echo; echo "=== Mars hardware"
XT_HOST=mars bash mars_cmd.sh 'lscpu | grep -E "Model name|^CPU\(s\)|MHz" | sed "s/  */ /g"; nvidia-smi --query-gpu=name --format=csv,noheader'
} > ub_why_slow.txt 2>&1
cat ub_why_slow.txt
