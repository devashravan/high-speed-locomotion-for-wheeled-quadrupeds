#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
"$PY" -W ignore jit_parity.py pk/rt3x/final.pt rt3x cpu
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -i "$K" $M "mkdir -p claude_stab/obj5/pk/rt3x"
scp -q -i "$K" pk/rt3x/final.pt $M:claude_stab/obj5/pk/rt3x/
scp -q -i "$K" rt3x_ref.npy patch_m29.py patch_m32.py patch_m34.py m34_setup.sh m34_eval.sh m34_check100.sh m34_progress.sh m34_go_remote.sh $M:claude_stab/obj5/
ssh -i "$K" $M "bash claude_stab/obj5/m34_go_remote.sh"
