#!/usr/bin/env bash
# Mars (CPU): two more measured-law sweeps (tools/deva_sweep.sh LAW=measured), 24 Nov:
#  1. the DRIFTED control (MeasFast label 174) at the same 6.0 cap: does the drift buy same-side wheel clearance
#     (Stab2-250 brushes front against rear wheel on 10 cm obstacles and with 30 ms latency on the measured law)?
#  2. Stab2-250 with the forward limit of deploy.yaml at 5.0 (a scratch copy; nothing but twist_command.lin_vel_x
#     changes): are those brushes and the stacked falls a matter of speed?
# Usage: sweep2.sh [jobs]
H=$HOME/claude_stab; cd $H; J=${1:-12}
R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_measfast | tail -1)
REF=$H/ckpt/pkg_stab2_250_cap6
mkdir -p ckpt/pkg_measfast_174_cap6 ckpt/pkg_stab2_250_cap5
cp $R/model_174_jit.pt ckpt/pkg_measfast_174_cap6/ && rm -rf ckpt/pkg_measfast_174_cap6/params && cp -r $REF/params ckpt/pkg_measfast_174_cap6/
cp $REF/model_250_jit.pt ckpt/pkg_stab2_250_cap5/ && rm -rf ckpt/pkg_stab2_250_cap5/params && cp -r $REF/params ckpt/pkg_stab2_250_cap5/
$HOME/venvs/dhav/bin/python - <<'EOF'
import os, re
p = os.path.expanduser("~/claude_stab/ckpt/pkg_stab2_250_cap5/params/deploy.yaml")
s = open(p, "rb").read().decode()
new, n = re.subn(r"(twist_command:\r?\n  lin_vel_x:\r?\n  - -1\.0\r?\n  - )6\.0", r"\g<1>5.0", s)
assert n == 1, n
open(p, "wb").write(new.encode())
print("cap 5.0 written")
EOF
LAW=measured bash tools/deva_sweep.sh measfast_174 $H/ckpt/pkg_measfast_174_cap6/model_174_jit.pt $J
LAW=measured bash tools/deva_sweep.sh stab2_250_cap5 $H/ckpt/pkg_stab2_250_cap5/model_250_jit.pt $J
echo SWEEP2_DONE > $H/speed/sweep2.done
