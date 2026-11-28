#!/usr/bin/env bash
# What the queued Slurm job runs when it starts (tools/slurm_job.sbatch calls this file). EDIT THIS FILE to change the
# work while the job waits in the queue; the job reads it only when it starts.
# Current payload (27 Nov): the C2 distillation that was cut short, complete (80 updates from probe 1185) + its
# held-out screen inside the same allocation.
set -u
cd $HOME/claude_stab
XT_FG=1 bash tools/c2_go.sh
echo "PAYLOAD_DONE rc $? $(date)"
