#!/usr/bin/env bash
# Phase 2 price list, wheels (28 Nov, Codex 156 run 1), NO TRAINING: the base d2g @1528 with its WHEEL targets projected
# so the requested wheel torque stays within alpha x the wheel's torque-speed line (gov95.py "wheels" mode, from the
# newest observation frame; legs untouched):
#   w98 = alpha 0.98, w94 = alpha 0.94, w94f = alpha 0.94 + motoring torque faded out between 39.0 and 39.8 rad/s
# 12-seed dashes at 0 / 30 ms (peak, gaps) + the team lead's eval at commands 5 / 6 / 7 (request shares, wheel speed).
# Waits for other evaluator batches. -> tools/p2_wheels.txt, tools/p2_wheels_over95.txt, Desktop\torque_study\<label>\
cd "D:/inter iit/collab/tools"
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes gov95.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh 'cd claude_stab; [ "$(df -Pm / | awk "NR==2 {print \$4}")" -ge 600 ] || { echo "disk low"; exit 1; }; while pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null; do sleep 15; done; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; S=$C/pkg_2026-11-28_01-35-09_d2g_1528_c70; POL=""; LAB="";
mk() { P=$C/pkg_p2_$1; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/; $PY -W ignore tools/gov95.py $S/model_jit.pt $P/model_jit.pt $2 measured wheels $3 || exit 1; POL="$POL p2_$1=$P/model_jit.pt"; LAB="$LAB p2_$1"; };
mk w98 0.02 0; mk w94 0.06 0; mk w94f 0.06 39.0;
rm -rf speed/hs_measured/p2_*; (for L in w98 w94 w94f; do bash evalhs/run_hs.sh p2_$L $C/pkg_p2_$L/model_jit.pt 5.0 6.0 7.0 & done; wait) &
XT_D1_KINDS=F XT_JOBS=14 $PY -W ignore tools/d1_meas.py speed/d1 d2g013509_1528=$S/model_jit.pt $POL; XT_PA_CASE=F__lat0 $PY -W ignore tools/posture_audit.py speed/d1 d2g013509_1528 $LAB; for L in $LAB; do find speed/d1 -path "*$L*" -name timeseries.npz -delete; done; find speed/d1 -name "*.log" -size -300k -delete; wait; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; echo P2W_DONE' > p2_wheels.txt 2>&1
grep -a "peak mean\|^F__lat0\|P2W_DONE\|disk low\|Traceback" p2_wheels.txt | cut -c1-230
XT_P0_OUT=p2_wheels_over95.txt bash p0_fetch.sh p2_w98 p2_w94 p2_w94f > /dev/null 2>&1
grep -a "^==\|wheel\|vx  7.0.*calf" p2_wheels_over95.txt | cut -c1-200
