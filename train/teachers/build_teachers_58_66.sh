#!/usr/bin/env bash
# Rebuild the teacher files of stages 58-66 (m18v ... m36b) from shipped checkpoints and compare each with the shipped
# teacher in checkpoints/teachers/ (largest action difference on recorded dash inputs; 0 = identical network output).
# Every teacher is a policy wrapped in small observation / action rules (TorchScript, CPU, about 2 minutes in total).
# Usage (repository root): bash train/teachers/build_teachers_58_66.sh [out dir, default /tmp/teachers_58_66]
set -eu
PY=${PYTHON:-python}
T=train/teachers; C=checkpoints; IN=checkpoints/teachers/inputs; O=${1:-/tmp/teachers_58_66}
mkdir -p "$O"
run() { "$PY" -W ignore "$@" | tail -1; }

# 58 m18v: m17a + slope rule (speed estimate raised uphill, fading out at 25 deg) + yaw-rate feedback on the shown yaw command
run $T/vbias.py $C/57_m17a/model_4415_jit.pt "$O/slopeF25ys2_for_m18t.pt" "b=3.5,s=0.10:0.24,c=3:4,wm=0,wcap=41,b25=0.01,ys=2"
# 59 m20b / 60 m22: parent + front-calf target change limited to 0.6 rad per step (objective 2)
run $T/smooth.py $C/58_m18v/model_4724_jit.pt "$O/smoothc06_for_m20.pt" 1 0.6 1000 1000 1000 1000 0
run $T/smooth.py $C/59_m20b/model_5033_jit.pt "$O/smoothc06_m20b_for_m22.pt" 1 0.6 1000 1000 1000 1000 0
# 61 m25 / 62 m26: g1 = m22 + legs fill what the speed-limited wheels cannot give (wheel speed shown higher only when the
# wheels are maxed out); turn rows: f112 = m22 with its wheel-speed inputs scaled x1.1218 inside the first layer
run $T/gsat.py $C/60_m22/model_5342_jit.pt "$O/g1_for_m25.pt" 37 0.6 2.0 5 0.20 0.95
run $T/fold.py $C/60_m22/model_5342.pt $C/60_m22/model_5342_jit.pt 1.1218 "$O/f112_model.pt" "$O/f112_turn_for_m25.pt"
# 63-66: X6 = model_5500 (input, see checkpoints/teachers/inputs/README.md) + command feedback k 3 through m22's speed
# estimate (inputs/m22_wrapper.pt)
run $T/x6teach.py $IN/model_5500_jit.pt $IN/m22_wrapper.pt "$O/x6k3.pt" 3
#   63 m32 (rt03): wheel cap 0.90 above 27 rad/s, rear-knee early return 0.10, rear thighs +0.03 rad
run $T/kcap.py "$O/x6k3.pt" "$O/_c.pt" 0.90 0 rear 0.90 27 99
run $T/kret.py "$O/_c.pt" "$O/_r10.pt" 0.10
run $T/joff.py "$O/_r10.pt" "$O/m32_teacher.pt" "9:0.03,13:0.03"
#   64 m34 (rt3x): as rt03 with rear-knee return 0.12 and front-knee trim 0.08
run $T/kret.py "$O/_c.pt" "$O/_r12.pt" 0.12
run $T/joff.py "$O/_r12.pt" "$O/_j.pt" "9:0.03,13:0.03"
run $T/kfront.py "$O/_j.pt" "$O/m34_teacher.pt" 0.08
stack() {   # $1 base jit, $2 out: proportional shake rule (X6Q, k 3) + the rt3x rule stack
  run $T/x6qteach.py "$1" $IN/m22_wrapper.pt "$O/_q.pt" 3 1.0 3.0 2.0
  run $T/kcap.py "$O/_q.pt" "$O/_qc.pt" 0.90 0 rear 0.90 27 99
  run $T/kret.py "$O/_qc.pt" "$O/_qr.pt" 0.12
  run $T/joff.py "$O/_qr.pt" "$O/_qj.pt" "9:0.03,13:0.03"
  run $T/kfront.py "$O/_qj.pt" "$2" 0.08
}
#   65 m35 (rt3q10): slope rule on model_5500 + the team lead's proportional shake rule, then the rt3x stack
run $T/vbias.py $IN/model_5500_jit.pt "$O/_s35.pt" "b=3.5,s=0.10:0.24,c=3.0:4.0,ih=1"
stack "$O/_s35.pt" "$O/m35_teacher.pt"
#   66 m36b (rt3r25): as rt3q10 plus a rough-ground speed-estimate bias rb 2.5
run $T/rbias.py $IN/model_5500_jit.pt "$O/_rb.pt" "b=3.5,s=0.10:0.24,c=3.0:4.0,rb=2.5,qw=1.0"
stack "$O/_rb.pt" "$O/m36b_teacher.pt"

for f in slopeF25ys2_for_m18t smoothc06_for_m20 smoothc06_m20b_for_m22 g1_for_m25 f112_turn_for_m25 m32_teacher m34_teacher \
         m35_teacher m36b_teacher; do
  echo "$f: $("$PY" -W ignore $T/cmp_jits.py $C/teachers/$f.pt "$O/$f.pt" | head -1)"
done
