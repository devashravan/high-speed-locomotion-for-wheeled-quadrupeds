#!/usr/bin/env bash
# Build the teacher of stage 53_m14 from the shipped m13 policy and the Phase4 tracker, then compare it with the
# teacher file the training used (checkpoints/teachers/tv6_for_m14.pt).
# Every step is a stateless TorchScript wrapper around a trained policy (method: docs/METHOD_RULE_TEACHERS.md):
#   P1  = topmap(m13)                                   asked 6.0-6.5 m/s is shown as 6.0-7.0
#   X9  = topmap(gshift(bturn(deltalat(m13, tracker)))) sideways and yaw inside the trot, carried frame below 3.2 m/s
#   tv6 = veto(P1, X9)                                  back to P1 while the trunk shakes or the yaw / lateral command changes
# Usage: bash train/teachers/build_m14_teacher.sh [out dir, default build/teacher_m14]
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
T="$REPO/train/teachers"; PY="${PYTHON:-python}"
OUT="${1:-$REPO/build/teacher_m14}"; mkdir -p "$OUT"
M13="$REPO/checkpoints/52_m13/model_2980_jit.pt"
DONOR="$REPO/checkpoints/14_p4_track2/model_6998_jit.pt"
"$PY" -W ignore "$T/topmap.py"   "$M13" "$OUT/P1.pt" "c0=6.0,c1=6.5,ct=7.0"
"$PY" -W ignore "$T/deltalat.py" "$M13" "$DONOR" "$OUT/X9_1.pt" "c=3.4:3.9,k=1,j=leg,ax=y,y=0.1:0.2,ycap=0.6"
"$PY" -W ignore "$T/bturn.py"    "$OUT/X9_1.pt" "$OUT/X9_2.pt" "c=3.5:4.1,y=0.2:0.4,kh=1,ks=1,kw=1,kb=1,kp=0.3,ksy=0.2,a=3.0,cc0=7.0,cc1=5.3,w0=0.2,w1=0.45,ge=0.15,bm=1"
"$PY" -W ignore "$T/gshift.py"   "$OUT/X9_2.pt" "$OUT/X9_3.pt" "y=0.2:0.4,x=0.3:0.8,xo=3.3:3.8,vmax=3.3,cres=0.4,gr=1.0,kb=1,kcw=0.82,kcy=0.85"
"$PY" -W ignore "$T/topmap.py"   "$OUT/X9_3.pt" "$OUT/X9.pt" "c0=6.0,c1=6.5,ct=7.0"
"$PY" -W ignore "$T/veto.py"     "$OUT/P1.pt" "$OUT/X9.pt" "$OUT/tv6.pt" "q=2.0:2.6,d=0.03:0.08"
"$PY" -W ignore "$T/compare_teachers.py" "$OUT/tv6.pt" "$REPO/checkpoints/teachers/tv6_for_m14.pt"
