#!/usr/bin/env bash
# Laptop: upload the m30 pieces to Mars, run the X6 GPU parity check, then m30_setup.sh smoke.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "mkdir -p claude_stab/obj5/pk/x6k3"
scp -q -i "$K" patch_m30.py m30_setup.sh x6_parity.py x6_parity_inputs.npy x6_parity_ref.npy $M:claude_stab/obj5/
scp -q -i "$K" pk/x6k3_teacher.pt $M:claude_stab/obj5/pk/
scp -q -i "$K" pk/x6k3/final.pt pk/x6k3/deploy.yaml $M:claude_stab/obj5/pk/x6k3/
echo "== parity on the Mars GPU"
ssh -i "$K" $M "cd claude_stab/obj5; CUDA_VISIBLE_DEVICES=0 ~/venvs/dhav/bin/python -W ignore x6_parity.py cuda 2>&1 | tail -4"
echo "== smoke"
ssh -i "$K" $M "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; bash claude_stab/obj5/m30_setup.sh smoke 400 0.25 2>&1 | tail -80"
