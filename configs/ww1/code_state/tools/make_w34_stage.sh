#!/usr/bin/env bash
# W 34 stage setup (4 Dec, uneven-ground speed study): a WheelW-task stage that starts from a wheel-adapted policy
# (ww1 @5500 or a later one) with the wheel top speed FIXED at 34 rad/s on every env (the hardware wheel): no draw
# range, no 40 -> 30 ramp, no mid-episode redraw. The parent is already adapted to the slow wheel, so the teacher sees
# the true wheel speeds (XT_WW_TEACH=0; the x 40 / W view was only for teaching m22). Start, hold target (anchor) and
# teacher all become the given parent, so before any new option is added the labels are the parent itself.
# Later stages (flat IMU shake, terrain) append their own options to the file this writes.
#
#   bash scripts/collab_tools/wheelw/make_w34_stage.sh <src.env> <run> <parent model_N.pt> <parent jit> [updates=300]
#   e.g. ... train/stages/ww1.env fs1 runs/ww1_5500/model_5500.pt runs/ww1_5500/model_5500_jit.pt
# Paths are relative to the repo root (written as ${REPO}/...). To change the wheel later: edit the five XT_WW_ lines.
set -euo pipefail
SRC=${1:?usage: make_w34_stage.sh <src.env> <run> <parent.pt> <parent_jit.pt> [updates]}
RUN=${2:?run name}
PAR=${3:?parent checkpoint (training state .pt)}
JIT=${4:?parent jit}
ITERS=${5:-300}
W=34
[ -f scripts/mjlab/train.py ] || { echo "run from the repo root" >&2; exit 1; }
[ -f "$SRC" ] || { echo "no file $SRC" >&2; exit 1; }
grep -q 'Phase4-WheelW' "$SRC" || { echo "$SRC is not a WheelW stage file" >&2; exit 1; }
OUT=train/stages/$RUN.env
# every start / anchor / init path -> the parent; the sprint teacher jit -> the parent's jit; drop the old XT_WW_ lines
sed -E -e "s#\\\$\{REPO\}/(runs|checkpoints|logs)/[^\"]*final_weights\.pt#\${REPO}/$PAR#g" \
       -e "s#^(export )?STAGE_RESUME=.*#STAGE_RESUME=\"\${REPO}/$PAR\"#" \
       -e "s#^export XT_D2_P_JIT=.*#export XT_D2_P_JIT=\"\${REPO}/$JIT\"#" \
       -e "s#^(export )?STAGE_RUN_NAME=.*#STAGE_RUN_NAME=\"$RUN\"#" \
       -e "s#^(export )?STAGE_ITERS=.*#STAGE_ITERS=\"$ITERS\"#" \
       -e "s#^export XT_D2_RUN=.*#export XT_D2_RUN=\"$RUN\"#" \
       -e "s#^export XT_D2_UPDATES=.*#export XT_D2_UPDATES=\"$ITERS\"#" \
       -e "/^export XT_WW_/d" -e "/^# WheelW \(4 Dec\)/d" \
       "$SRC" > "$OUT"
STEPS=$(bash -c ". '$OUT' >/dev/null 2>&1; echo \${STAGE_STEPS:-48}")
cat >> "$OUT" <<EOF
# W $W (4 Dec): wheel top speed fixed at $W rad/s on every env (hardware wheel); parent already wheel-adapted
export XT_WW_RANGE="$W,$W"
export XT_WW_CORE="$W,$W"
export XT_WW_CORE_FRAC="1.0"
export XT_WW_START="$W"
export XT_WW_RAMP="0"
export XT_WW_REDRAW_S="2,6"
export XT_WW_REDRAW_FRAC="0.0"
export XT_WW_TEACH="0"
export XT_WW_PLAY="$W"
export XT_WW_SPU="$STEPS"
EOF
echo "== $OUT (changes against $SRC)"
diff "$SRC" "$OUT" || true
echo "== input files named in $OUT"
miss=0
for p in $(grep -oE '(checkpoints|runs|logs)/[^" ]+\.pt' "$OUT" | sort -u); do
  if [ -f "$p" ]; then echo "  ok      $p"; else echo "  MISSING $p"; miss=1; fi
done
[ $miss = 0 ] && echo "all inputs present" || echo "copy the missing files (same relative paths) before training"
