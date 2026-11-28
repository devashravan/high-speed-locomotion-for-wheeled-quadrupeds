#!/usr/bin/env bash
# Shared machine: choose an idle GPU (memory used < 500 MiB and utilisation < 10 %, highest index first) and write its
# index to $HOME/GPU for b1_run.sh. Exits 1 (and removes the file) if none is idle. Usage: pick_gpu.sh
G=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
    | awk -F', ' '$2 < 500 && $3 < 10 {print $1}' | sort -rn | head -1)
if [ -z "$G" ]; then rm -f $HOME/GPU; echo "pick_gpu: no idle GPU"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; exit 1; fi
echo $G > $HOME/GPU
echo "pick_gpu: using GPU $G"
