#!/usr/bin/env bash
# Local, read-only: the newest Slurm output file on ub (what the payload printed) and whether a job is still queued.
# Usage: ub_tail.sh [lines]
cd "D:/inter iit/collab/tools"
N=${1:-70}
bash ub_cmd.sh "cd \$HOME/claude_stab; echo \"jobs: \$(squeue -h -u \$(id -un) | wc -l)\"; f=\$(ls -t slurm_*.out | head -1); echo \$f; tail -$N \$f | cut -c1-400"
