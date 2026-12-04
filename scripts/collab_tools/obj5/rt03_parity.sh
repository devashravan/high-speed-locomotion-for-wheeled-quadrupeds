#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
"$PY" -W ignore jit_parity.py pk/rt03/final.pt rt03 cpu
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" rt03_ref.npy patch_m31.py m31_setup.sh $M:claude_stab/obj5/
ssh -i "$K" $M "cd claude_stab/obj5; CUDA_VISIBLE_DEVICES=0 ~/venvs/dhav/bin/python -W ignore jit_parity.py pk/rt03/final.pt rt03 cuda 2>&1 | tail -2"
