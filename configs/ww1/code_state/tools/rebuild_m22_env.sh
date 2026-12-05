#!/usr/bin/env bash
# Rebuild m22's stage file (4 Dec). The training machine's train/stages/m18v.env, m20.env, m20b.env and m22.env were
# never pushed; the last stage file in git is train/stages/57_m17a.env on origin/final-submission. This script replays
# the documented chain on top of it:
#   m17a -> m18v  parent + every hold target/init = m17a @4415, teacher slopeF25ys2_for_m18t.pt, slope column on,
#                 slope rows pinned, copy weight x0.1 on climbing rows (runs/m18v_4724/MODEL_CARD.md, patch_m18v.py)
#   m18v -> m20   parent/anchor m18v @4724, teacher smoothc06_for_m20.pt (scripts/collab_tools/obj2/m20_setup.sh)
#   m20  -> m20b  + XT_D2_E_FLAT=1, XT_D2_BAND_W=-1 (CHANGES.md 3537, AUTOPILOT_LOG 13:10)
#   m20b -> m22   parent/anchor m20b @5033, teacher smoothc06_m20b_for_m22.pt, + XT_B4_* (obj4/m22_setup.sh)
# The code side of m22 is already in the repo: phase4_arm21s_env_cfg.py and rl/joint_bc.py have the same md5 as
# scripts/collab_tools/m18s/*_m22.py.
#
# NOT recorded anywhere in git (values set on the training machine for m18v); defaults below are inferred, override
# them by exporting the variable before running:
#   M18V_SLOPE="0.12"        column share: m18s's value (222_brief_slope_yaw.md); m18v said "m17a recipe + pins + BCW"
#   M18V_RANGE="0.25,0.47"   slope 14-25 deg over rows 0-19 (the example in patch_m18v.py's docstring)
#   M18V_PIN="0,19"          "slope rows pinned at every curriculum level" (MODEL_CARD): uniform over all rows
#   M18V_BCW="0.1"           copy weight x0.1 on climbing rows (MODEL_CARD, CHANGES.md 3536): recorded
#   M18V_LINE / M18V_WHEAD   m18u / m18t options, assumed off (m18v card: more heading drift without a heading hold)
# If the training machine is reachable, its real file wins: grep XT_D2_SLOPE ~/claude_stab/m16p/train/stages/m18v.env
#
#   bash scripts/collab_tools/wheelw/rebuild_m22_env.sh [57_m17a.env]   (default: read it from origin/final-submission)
# Writes train/stages/m22.env. Then: bash scripts/collab_tools/wheelw/make_stage.sh train/stages/m22.env ww1
set -euo pipefail
[ -f scripts/mjlab/train.py ] || { echo "run from the repo root" >&2; exit 1; }
mkdir -p train/stages
OUT=train/stages/m22.env
if [ -n "${1:-}" ]; then cp "$1" "$OUT.m17a"; else git show origin/final-submission:train/stages/57_m17a.env > "$OUT.m17a"; fi
tr -d '\r' < "$OUT.m17a" > "$OUT.tmp" && mv "$OUT.tmp" "$OUT.m17a"
grep -q 'STAGE_RUN_NAME="m17a"' "$OUT.m17a" || { echo "not the m17a stage file" >&2; exit 1; }
sed -e 's#checkpoints/56_m16g/model_4106.pt#checkpoints/m20b/model_5033.pt#g' \
    -e 's#checkpoints/teachers/f2_for_m17.pt#checkpoints/teachers/smoothc06_m20b_for_m22.pt#' \
    -e 's#^STAGE_RUN_NAME="m17a"#STAGE_RUN_NAME="m22"#' \
    -e 's#^export XT_D2_RUN="m17a"#export XT_D2_RUN="m22"#' \
    -e 's#^export XT_D2_E_FLAT=.*#export XT_D2_E_FLAT="1"#' \
    -e 's#^export XT_D2_BAND_W=.*#export XT_D2_BAND_W="-1"#' \
    -e '2s#.*#\# REBUILT (4 Dec) from 57_m17a.env by scripts/collab_tools/wheelw/rebuild_m22_env.sh; m18v slope values inferred#' \
    "$OUT.m17a" > "$OUT"
cat >> "$OUT" <<EOF
# m18v (3 Dec): slope column, rows pinned, copy x${M18V_BCW:-0.1} on climbing rows  [share/range/pin inferred, see rebuild script]
export XT_D2_SLOPE="${M18V_SLOPE:-0.12}"
export XT_D2_SLOPE_RANGE="${M18V_RANGE:-0.25,0.47}"
export XT_D2_SLOPE_PIN="${M18V_PIN:-0,19}"
export XT_D2_SLOPE_BCW="${M18V_BCW:-0.1}"
export XT_D2_SLOPE_LINE="${M18V_LINE:-0}"
export XT_D2_SLOPE_WHEAD="${M18V_WHEAD:-0}"
# m20b (3 Dec): smoothing labels on flat unloaded straight rows only (set above: XT_D2_E_FLAT=1, XT_D2_BAND_W=-1)
# m22 (3 Dec night, objective 4): drifting actuator delay (0-20 ms, hold 20-500 ms log-uniform) on 35 % of envs, copy weight x0.1 there
export XT_B4_JIT_FRAC="0.35"
export XT_B4_JIT_MAX="4"
export XT_B4_TAU="20,500"
export XT_B4_JIT_BCW="0.1"
EOF
echo "== $OUT (changes against 57_m17a.env)"
diff "$OUT.m17a" "$OUT" || true
rm -f "$OUT.m17a"
