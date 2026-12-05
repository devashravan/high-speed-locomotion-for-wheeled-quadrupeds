#!/usr/bin/env bash
# WheelW stage setup (4 Dec): the m22 copy stage, re-run on the organiser's slower wheel (nominal 35 rad/s, drawn
# 30-40 with half the draws in 34-36, some envs redrawn mid-episode), task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-
# Phase4-WheelW. Start, hold target (anchor) and sprint teacher are all m22 @5342, so at W = 40 every label is m22
# itself; the WheelTrackBCPPO teacher sees the wheel speeds x 40 / W (validated on m22: 6.25-6.82 m/s at W 30-39).
#
#   bash scripts/collab_tools/wheelw/make_stage.sh <m22.env> [run name, default ww1] [updates, default 310]
# Writes train/stages/<run>.env (+ train/run_stage.sh if missing) from m22's own stage file and lists every input
# file it needs that is not on this machine. Run from the repo root. Then:
#   bash train/run_stage.sh <run> smoke     # 13 updates on 256 envs
#   bash train/run_stage.sh <run>           # full stage
set -euo pipefail
SRC=${1:?usage: make_stage.sh <m22.env> [run name] [updates]}
RUN=${2:-ww1}
ITERS=${3:-310}
[ -f "$SRC" ] || { echo "no file $SRC" >&2; exit 1; }
[ -f scripts/mjlab/train.py ] || { echo "run from the repo root" >&2; exit 1; }
mkdir -p train/stages
[ -f train/run_stage.sh ] || tr -d "\015" < scripts/collab_tools/mars_train/run_stage.sh > train/run_stage.sh
M22_CKPT=runs/m22_5342/final_weights.pt
M22_JIT=runs/m22_5342/final.pt
OUT=train/stages/$RUN.env
sed -e "s#checkpoints/m20b/model_5033.pt#$M22_CKPT#g" \
    -e "s#checkpoints/teachers/smoothc06_m20b_for_m22.pt#$M22_JIT#g" \
    -e "s#^\(export \)\{0,1\}STAGE_TASK=.*#STAGE_TASK=\"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-WheelW\"#" \
    -e "s#^\(export \)\{0,1\}STAGE_RUN_NAME=.*#STAGE_RUN_NAME=\"$RUN\"#" \
    -e "s#^\(export \)\{0,1\}STAGE_ITERS=.*#STAGE_ITERS=\"$ITERS\"#" \
    -e "s#^export XT_D2_RUN=.*#export XT_D2_RUN=\"$RUN\"#" \
    -e "s#^export XT_D2_UPDATES=.*#export XT_D2_UPDATES=\"$ITERS\"#" \
    "$SRC" > "$OUT"
cat >> "$OUT" <<'EOF'
# WheelW (4 Dec): wheel top speed per env, nominal 35 rad/s; teacher sees wheel speeds x 40 / W (wheel_bc.py)
export XT_WW_RANGE="30,40"
export XT_WW_CORE="34,36"
export XT_WW_CORE_FRAC="0.5"
export XT_WW_START="40"
export XT_WW_RAMP="150"
export XT_WW_REDRAW_S="2,6"
export XT_WW_REDRAW_FRAC="0.3"
export XT_WW_TEACH="1"
EOF
# XT_WW_SPU must match the rollout length (W ramp is counted in env steps)
STEPS=$(bash -c ". '$OUT'; echo \${STAGE_STEPS:-48}")
echo "export XT_WW_SPU=\"$STEPS\"" >> "$OUT"
echo "== $OUT (changes against $SRC)"
diff "$SRC" "$OUT" || true
echo "== input files named in $OUT"
miss=0
for p in $(grep -oE '(checkpoints|runs|teachers)/[^" ]+\.pt' "$OUT" | sort -u); do
  if [ -f "$p" ]; then echo "  ok      $p"; else echo "  MISSING $p"; miss=1; fi
done
grep -q 'Phase4-WheelW' "$OUT" || { echo "STAGE_TASK not set to WheelW: check the stage file" >&2; exit 1; }
[ $miss = 0 ] && echo "all inputs present" || echo "copy the missing files (same relative paths) before training"
