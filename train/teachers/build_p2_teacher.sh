#!/usr/bin/env bash
# Rebuild the teacher of stage 45 (p2): the mid / low-speed posture teacher "m3" = p1 @2080 with two pwrap.py layers
#   layer 1, commands 0.5-1 fading in, out at 3.5-4.5:  front calf +0.10, front thigh -0.05, front hips out 0.03 rad
#   layer 2, commands 3.5-4 fading in, out at 5-5.5:    hips out front 0.04 / rear 0.02 rad
# These are the recorded settings of the original build (28 Nov). The original teacher file was lost; this rebuild uses
# the same base file (md5 ccf2710738aed25166a9ba08248b8164; 15f983e75b597bd889dcd007cc018cb1 before its embedded build paths were removed, same weights and code;
# identical to the one the original was built from) and
# gives identical actions with the pwrap.py of that day and today's (difference 0), but cannot be compared with the
# lost original itself. The result is shipped as checkpoints/teachers/m3_for_p2_rebuilt.pt.
# Usage: bash train/teachers/build_p2_teacher.sh [out dir, default build/teacher_p2]
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
T="$REPO/train/teachers"; PY="${PYTHON:-python}"
OUT="${1:-$REPO/build/teacher_p2}"; mkdir -p "$OUT"
P1="$REPO/checkpoints/44_p1/model_2080_jit.pt"
"$PY" -W ignore "$T/pwrap.py" "$P1" "$OUT/stage1.pt" "gate=0.5:1,gout=3.5:4.5,fc=0.10,ft=-0.05,fh=0.03"
"$PY" -W ignore "$T/pwrap.py" "$OUT/stage1.pt" "$OUT/m3.pt" "gate=3.5:4,gout=5:5.5,fh=0.04,rh=0.02"
"$PY" -W ignore "$T/compare_teachers.py" "$OUT/m3.pt" "$REPO/checkpoints/teachers/m3_for_p2_rebuilt.pt"
