#!/usr/bin/env bash
# Same tests as umang_test.sh for another candidate recovery teacher. Usage: teacher_test.sh <label> <jit>
# -> speed/teacher_<label>.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; RITH=$PWD/rith
L=$1; U=$2; OUT=speed/teacher_$L.txt
: > $OUT
rm -rf speed/tt_s0_$L speed/tt_stops_$L
echo "=== $(date +%H:%M) 100 m dash at the cap, 6 seeds" >> $OUT
$PY tools/s0_eval.py speed/tt_s0_$L $L=$U 2>/dev/null | tail -2 >> $OUT
$PY tools/peak_seeds.py speed/tt_s0_$L $L >> $OUT 2>&1
echo "=== $(date +%H:%M) stop check: derating off / STRONG (0.05 rad, kp x0.1)" >> $OUT
XT_CASES=dash0,dash10,push3,uneven8,mixed XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=10 \
  $PY tools/stop_eval.py speed/tt_stops_$L $L=$U 2>/dev/null | grep -E " (off|on ) \|" | awk -F'|' '{print $1 "|" $2 "|" $3 "|" $4 "|" $7}' >> $OUT
echo "=== $(date +%H:%M) push ladder (3 alternating side pushes at max command, 6 seeds)" >> $OUT
for F in "250 0.1" "350 0.1" "450 0.1" "450 0.2"; do
  set -- $F
  for s in 0 1 2 3 4 5; do
    O=speed/um_push/${L}_f$1_d$2_s$s
    rm -rf $O
    ( cd $RITH && PYTHONPATH=$RITH MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 $PY scripts/eval_scenario_dhav1w.py \
        --policy $U --name p --leg-curve measured --no-plot --seed 0 --noise-seed $s --obs-noise 1 --heading-hold line \
        --cmd-vel max 0 0 --distance 100 --push-force $1 --push-dur $2 --push-count 3 --push-side alternate \
        --out $HOME/claude_stab/$O > /dev/null 2>&1 ) &
  done
  wait
done
$PY tools/push_cmp.py speed/um_push $L umang a1c739 >> $OUT 2>&1
echo "=== $(date +%H:%M) air time (dash, all-wheel force < 5 N)" >> $OUT
$PY - $L >> $OUT 2>&1 <<'EOF'
import glob, json, os, sys
import numpy as np
lab = sys.argv[1]
S = os.path.expanduser(f"~/claude_stab/speed/tt_stops_{lab}")
r = []
for d in sorted(glob.glob(f"{S}/{lab}_dash0_d0_s*")):
    m = json.load(open(f"{d}/metrics.json"))["metrics"]; z = np.load(f"{d}/timeseries.npz")
    st = z["vx"] >= 0.9 * float(m["vx_held"])
    r.append(float((z["grf_total"][st] < 5.0).mean()))
print(f"{lab}: all-wheel flight {100 * np.mean(r):.1f} % of the steady sprint")
EOF
echo "=== $(date +%H:%M) wheel gap gate" >> $OUT
bash tools/stance_gate.sh teacher_$L $U 2>&1 | grep -E "^stance (s1 (official|noisy n)|E)" | cut -c1-330 >> $OUT
echo "=== $(date +%H:%M) turn in place" >> $OUT
PYTHONPATH=$PWD $PY tools/yaw_gate.py speed/y_gate teacher_$L=$U 2>/dev/null | tail -7 >> $OUT
echo "TEACHER_DONE $(date +%H:%M)" >> $OUT
cat $OUT
