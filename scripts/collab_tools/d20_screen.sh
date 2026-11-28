#!/usr/bin/env bash
# Local: Objective D.6 screen of named checkpoints of a run against the base d2g @1528, on Mars.
#   gait table from the wheel contact forces (d17_gait.py) at the D.6 commands, 2 noise seeds
#   12-seed dashes at 0 / 30 ms (peak, wheel gaps) + posture audit of the 0 ms dashes
# Usage: d20_screen.sh <run> <ckpt> [<ckpt> ...]      -> tools/d20_<run>.txt
cd "D:/inter iit/collab/tools"
RN=${1:?run}; shift; CK="$*"; [ -n "$CK" ] || { echo "no checkpoints"; exit 1; }
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes d17_gait.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab; RN=$RN; CK='$CK'; GAIT_ONLY=${XT_D20_GAIT_ONLY:-0};"' [ "$(df -Pm / | awk "NR==2 {print \$4}")" -ge 600 ] || { echo "disk low"; exit 1; }; while pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null; do sleep 15; done; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; BASE=$C/pkg_2026-11-28_01-35-09_d2g_1528_c70; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN | tail -1); STAMP=$(basename $R | cut -c12-19 | tr -d -); GP="d2g_1528=$BASE/model_jit.pt"; DP="d2g013509_1528=$BASE/model_jit.pt"; LAB="d2g013509_1528";
for M in $CK; do J=$R/model_${M}_jit.pt; [ -f $J ] || { echo "checkpoint $M not exported"; exit 1; }; P=$C/pkg_$(basename $R)_${M}_c70; mkdir -p $P; cp $J $P/model_jit.pt; rm -rf $P/params; cp -r $BASE/params $P/; GP="$GP ${RN}_$M=$P/model_jit.pt"; DP="$DP ${RN}${STAMP}_$M=$P/model_jit.pt"; LAB="$LAB ${RN}${STAMP}_$M"; done;
echo "run dir $R"; echo "=== $(date +%H:%M) gait (contact forces)";
XT_D17_CASES="5:0.5,5:-0.5,6:0.5,6:-0.5,7:0.5,7:-0.5,5:1,5:-1,6:1,6:-1,7:1,7:-1,5:0,6:0,7:0,0:1,1:0.5,2:0.5,4:0.5" XT_JOBS=16 PYTHONPATH=$PWD $PY -W ignore tools/d17_gait.py speed/d20_${RN}${STAMP} $GP; find speed/d20_${RN}${STAMP} -name timeseries.npz -delete;
[ "$GAIT_ONLY" = 1 ] && { df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; echo D20_DONE; exit 0; };
echo "=== $(date +%H:%M) dashes"; XT_D1_KINDS=F XT_JOBS=16 $PY -W ignore tools/d1_meas.py speed/d1 $DP; XT_PA_CASE=F__lat0 $PY -W ignore tools/posture_audit.py speed/d1 $LAB; find speed/d1 -name "*.log" -size -300k -delete; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; echo D20_DONE' > d20_$RN.txt 2>&1
grep -a "FAILED\|Traceback\|not exported\|disk low" d20_$RN.txt | head -5
grep -c . d20_$RN.txt
