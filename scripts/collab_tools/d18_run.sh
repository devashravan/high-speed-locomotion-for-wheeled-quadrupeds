#!/usr/bin/env bash
# D.5 step 0 (28 Nov), NO TRAINING: does a wider track in the dash cost peak speed or wheel gap? The base d2g @1528
# wrapped with hip_wrap.py (constant outward hip offset once the policy commands a hip more than ~3 deg inward, only
# above 3 m/s, straight, 2 s after the start; thighs / calves / wheels untouched). 12-seed dashes at 0 / 30 ms + the
# posture audit of the 0 ms dashes. -> tools/d18_hipwrap.txt
cd "D:/inter iit/collab/tools"
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes hip_wrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh 'cd claude_stab; [ "$(df -Pm / | awk "NR==2 {print \$4}")" -ge 600 ] || { echo "disk low"; exit 1; }; n=$(pgrep -fc "eval_scenario_dhav1w[.]py"); [ "$n" -gt 0 ] && { echo "evaluators running: $n"; exit 1; }; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; S=$C/pkg_2026-11-28_01-35-09_d2g_1528_c70; POL=""; LAB="";
mk() { P=$C/pkg_d18_$1; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/; $PY tools/hip_wrap.py $S/model_jit.pt $P/model_jit.pt $2 $3 $4 $5 || exit 1; POL="$POL d18_$1=$P/model_jit.pt"; LAB="$LAB d18_$1"; };
mk k0 0 0 0 0; mk fr04 10 0.04 10 0.04; mk fr08 10 0.08 10 0.08; mk fr12 10 0.12 10 0.12; mk r08 0 0 10 0.08; mk f08 10 0.08 0 0;
XT_D1_KINDS=F XT_JOBS=16 $PY -W ignore tools/d1_meas.py speed/d1 d2g013509_1528=$S/model_jit.pt $POL; XT_PA_CASE=F__lat0 $PY -W ignore tools/posture_audit.py speed/d1 d2g013509_1528 $LAB; for L in $LAB; do find speed/d1 -path "*$L*" -name timeseries.npz -delete; done; find speed/d1 -name "*.log" -size -300k -delete; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; echo D18_DONE' > d18_hipwrap.txt 2>&1
tail -60 d18_hipwrap.txt
