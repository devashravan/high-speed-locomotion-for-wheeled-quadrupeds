#!/usr/bin/env bash
# Local: push the Slurm job files + current tools to the cluster and submit ONE job (the account's limit is one job
# at a time: 1 GPU, 32 CPUs, 24 h). Refuses if this account already has a job queued or running.
cd "D:/inter iit/collab/tools"
bash push_tools.sh slurm_job.sbatch slurm_payload.sh c2_go.sh c2_watch.sh b1_run.sh patch_objc1.py patch_objc2.py ow_sum.py > /dev/null
bash mars_cmd.sh 'cd claude_stab; rm -f $HOME/GPU; n=$(squeue -h -u $(id -un) | wc -l); if [ $n -gt 0 ]; then echo "this account already has $n job(s):"; squeue -u $(id -un); exit 0; fi; [ -f c2a.log ] && mv c2a.log c2a_removed_1159.log; sbatch tools/slurm_job.sbatch; sleep 3; squeue -u $(id -un) -o "%.8i %.10P %.10j %.2t %.10M %.10l %.6C %.12b %.20S %R"; echo "--- position"; squeue -t PD --sort=-p -o "%.8i %.12u %.10Q %.12b %.20S %R" | head -12'
