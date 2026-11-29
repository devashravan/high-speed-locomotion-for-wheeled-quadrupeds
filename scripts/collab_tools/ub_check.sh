#!/usr/bin/env bash
# Local: READ-ONLY look at the ub cluster (ub, Slurm): is a GPU free, what is queued, does this account already
# have a job, and when would a 1-GPU job start (sbatch --test-only submits nothing). -> tools/ub_check.txt
cd "D:/inter iit/collab/tools"
bash ub_cmd.sh 'date -u +"%H:%M UTC"; echo "--- node"; sinfo -N -o "%N %T %C %G" 2>&1 | head -5; echo "--- GPUs allocated / total"; scontrol show node 2>/dev/null | grep -Eo "(AllocTRES|CfgTRES)=[^ ]*" | head -4; echo "--- queue (running R / pending PD)"; squeue -h -o "%t" 2>/dev/null | sort | uniq -c; squeue -o "%.8i %.10u %.2t %.10M %.11l %b %r" 2>/dev/null | head -22; echo "--- this account"; squeue -u narmety_vamshi 2>&1 | tail -4; echo "--- when would my job start"; cd $HOME/claude_stab 2>/dev/null && sbatch --test-only tools/slurm_job.sbatch 2>&1 | tail -2; echo "--- my folder"; ls $HOME/claude_stab/ckpt 2>/dev/null | head -12; df -h $HOME 2>/dev/null | tail -1' > ub_check.txt 2>&1
cat ub_check.txt
