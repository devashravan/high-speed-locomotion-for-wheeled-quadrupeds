#!/usr/bin/env bash
# Laptop: CPU reference of the provisional m31 teacher (r10w90t27), upload teacher + patches + setup to Mars, GPU parity.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
"$PY" -W ignore jit_parity.py pk/r10w90t27/final.pt r10w90t27 cpu
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "mkdir -p claude_stab/obj5/pk/r10w90t27"
scp -q -i "$K" pk/r10w90t27/final.pt $M:claude_stab/obj5/pk/r10w90t27/
scp -q -i "$K" jit_parity.py r10w90t27_ref.npy patch_m31.py m31_setup.sh $M:claude_stab/obj5/
ssh -i "$K" $M "cd claude_stab/obj5; CUDA_VISIBLE_DEVICES=0 ~/venvs/dhav/bin/python -W ignore jit_parity.py pk/r10w90t27/final.pt r10w90t27 cuda 2>&1 | tail -2"
