#!/usr/bin/env bash
# Launch one Phase 7 experiment and evaluate its final export on three terrain layouts.
set -euo pipefail

donor=${1:-runs/phase7_donor/model_5500.pt}
variant=${VARIANT:-Entry}
envs=${ENVS:-1024}
updates=${UPDATES:-250}
seed=${SEED:-42}
jobs=${JOBS:-2}
case "$variant" in Entry|Guided|Control|Recovery) ;; *) echo "Unknown Phase 7 variant: $variant" >&2; exit 1;; esac
if [[ ! -f "$donor" || "$donor" == *_jit.pt || ! "$updates" =~ ^[1-9][0-9]*$ ]]; then
    echo "Expected a raw donor checkpoint and a positive UPDATES count" >&2
    exit 1
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUTF8=1 XTERRA_LOG_BUCKET=phase7
unset XTERRA_WARM_START XTERRA_RESUME_FROM
stamp=$(date +%Y%m%d_%H%M%S)_$$
name="phase7_${variant}_${stamp}_s${seed}"
out="analysis/phase7/$name"
mkdir -p "$out"
python -u scripts/mjlab/train.py --task "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7$variant" \
    --num_envs "$envs" --max_iterations "$updates" --device cuda:0 --seed "$seed" \
    --warm_start "$donor" --run_name "$name" --logger tensorboard --headless 2>&1 | tee "$out/train.log"

runs=(logs/him_rsl_rl/mjlab/dhav1w/phase7/*"_$name")
checkpoint="${runs[0]}/model_$((updates - 1))_jit.pt"
[[ ${#runs[@]} == 1 && -f "$checkpoint" ]] || { echo "Missing final export $checkpoint" >&2; exit 1; }
for ceiling in 5 7.5; do
    for layout in 0 17 41; do
        python scripts/custom_eval_dhav1w.py --policy "$checkpoint" --vmax "$ceiling" --ref-speed 7 \
            --seed "$layout" --jobs "$jobs" --no-plots --motors --course-length 92 --out "$out/v${ceiling}_s${layout}" \
            --only dash_100m_step rough10_entry steps_fast waves_fast push_top_speed push_payload_speed \
                   payload_com_fr mixed_payload
    done
done
