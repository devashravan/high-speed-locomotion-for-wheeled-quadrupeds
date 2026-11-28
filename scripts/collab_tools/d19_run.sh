#!/usr/bin/env bash
# D.5 step 0b (28 Nov), NO TRAINING: does a longer wheelbase in the dash (front wheels forward / rear wheels back, by a
# thigh offset) open the same-side wheel distance, and what does it cost in peak? Base d2g @1528 wrapped with
# thigh_wrap.py; 12-seed dashes at 0 / 30 ms + posture audit of the 0 ms dashes. -> tools/d19_thighwrap.txt
cd "D:/inter iit/collab/tools"
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes thigh_wrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh 'cd claude_stab; [ "$(df -Pm / | awk "NR==2 {print \$4}")" -ge 600 ] || { echo "disk low"; exit 1; }; n=$(pgrep -fc "eval_scenario_dhav1w[.]py"); [ "$n" -gt 0 ] && { echo "evaluators running: $n"; exit 1; }; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; S=$C/pkg_2026-11-28_01-35-09_d2g_1528_c70; POL=""; LAB="";
mk() { P=$C/pkg_d19_$1; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/; $PY -W ignore tools/thigh_wrap.py $S/model_jit.pt $P/model_jit.pt $2 $3 || exit 1; POL="$POL d19_$1=$P/model_jit.pt"; LAB="$LAB d19_$1"; };
mk f30 30 0; mk f60 60 0; mk r30 0 30; mk f30r30 30 30; mk f60r30 60 30;
XT_D1_KINDS=F XT_JOBS=16 $PY -W ignore tools/d1_meas.py speed/d1 $POL; XT_PA_CASE=F__lat0 $PY -W ignore tools/posture_audit.py speed/d1 d2g013509_1528 d18_k0 $LAB; for L in $LAB; do find speed/d1 -path "*$L*" -name timeseries.npz -delete; done; find speed/d1 -name "*.log" -size -300k -delete; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; echo D19_DONE' > d19_thighwrap.txt 2>&1
tail -40 d19_thighwrap.txt
