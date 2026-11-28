#!/usr/bin/env bash
# Objective C replan step 2: distil the front-shift wrapper into a THROWAWAY copy of probe c1p1 @1185 (BC + DAgger,
# no PPO). Runs on the active machine from any directory. Usage: c2_go.sh [smoke]
#   teacher = frozen 1185; label on front-loaded episodes = offset_wrap.py FX7 gain 0.5 (front thigh -0.1225,
#   front knee +0.0545 rad); elsewhere the unwrapped 1185.
#   exposure: bars 50 % (rows 17-18 = 10 cm), flat 36 %, uneven 8 %, obstacles / rough 3 % each; on bars / uneven
#   75 % loaded with 10 kg, centre : front-centre = 1 : 2; rough dashes exactly 7.0 on half, else U(1, 7); 0 ms.
set -euo pipefail
case "${1:-}" in
  "")    run=c2a; iterations=${XT_C2_UPDATES:-80}; envs=4096 ;;
  smoke) run=c2smoke; iterations=3; envs=256 ;;
  *)     echo "Usage: $0 [smoke]" >&2; exit 2 ;;
esac
cd "$HOME/claude_stab"
if pgrep -f "$HOME/venvs/dhav/bin/python.*train[.]py[[:space:]]+--task" >/dev/null; then echo "Training already running." >&2; exit 1; fi
# On the Slurm cluster (ub) this must run INSIDE a Slurm job (the GPU comes from the allocation). Never start a GPU
# job there directly: an "idle" GPU in nvidia-smi can belong to someone's allocation (27 Nov: my direct run on GPU 5
# was removed after 6 min). XT_FG=1 = run in the foreground (Slurm job); otherwise a tmux session (Mars).
if command -v sbatch >/dev/null && [ -z "${SLURM_JOB_ID:-}" ]; then echo "Slurm cluster: submit with tools/slurm_submit.sh, not directly." >&2; exit 1; fi
rm -f "$HOME/GPU"
if [ -z "${XT_FG:-}" ] && tmux has-session -t =claude_c2 2>/dev/null; then echo "tmux session claude_c2 already exists." >&2; exit 1; fi
# Codex 136: the exact probe checkpoint, not a glob
init="$PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-27_14-20-03_c1p1/model_1185.pt"
[[ -f "$init" ]] || { echo "Missing $init" >&2; exit 1; }
py="$HOME/venvs/dhav/bin/python"
for p in patch_objb1 patch_objb1b patch_objb1c patch_objb3 patch_objc1 patch_objc2; do "$py" "tools/$p.py" "$PWD"; done
printf -v launch '%q ' env \
  XT_C1_OBSTACLES_SHARE=0.03 XT_C1_FLAT_SHARE=0.36 XT_C1_RANDOM_ROUGH_SHARE=0.03 XT_C1_UNEVEN_SHARE=0.08 XT_C1_BARS_SHARE=0.50 \
  XT_C1_HARD_FRAC=1.0 XT_C1_HARD_ROWS=17,18 XT_C1_LOAD_FRAC=0.75 XT_C1_CASE_WEIGHTS=1,2,0,0,0,0,0,0,0 XT_C1_TOP_FRAC=0.5 \
  XT_C1_PAYLOAD_KG=10.0 XT_C1_DASH_LO=1.0 XT_C1_DASH_HI=7.0 XT_C1_W_SUPPORT=0 XT_C1_W_MARGIN=0 \
  XT_C1_BAR_LOW_M=0.02 XT_C1_BAR_HIGH_M=0.10 XT_C1_BAR_TOP_M=0.12 XT_C1_BAR_RISE_ROW=17 XT_C1_BAR_TOP_ROW=19 \
  "XT_C2_UPDATES=$iterations" XT_C2_SAVE=10 XT_C2_KG=8.0 XT_C2_XMIN=0.05 XT_C2_YMAX=0.03 XT_C2_WGATE="${XT_C2_WGATE:-1.0}" \
  XT_C2_DQ=0,-0.1225,0.0545,0,0,-0.1225,0.0545,0,0,0,0,0,0,0,0,0 \
  "XT_W2A_TEACHER=$init" "XT_W2A_BETA=${XT_W2A_BETA:-1.0:10,0.5:15,0.25:15,0:40}" XT_W2A_LR="${XT_W2A_LR:-3e-5}" XT_W2A_EPOCHS=3 XT_W2A_MB=8192 \
  XT_B_TERM_ALL=1 XT_B_TASK=ObjC2 XT_B_BCMASK=0 XT_Y_BC=0 "XT_B_INIT=$init" "XT_B_ANCHOR=$init" XT_B_LR=1e-5 XT_B_FAIL=100 \
  XT_B_LAGS=0 XT_B_LAGP=1.0 XT_S_FRAC=0.5 XT_S_VLO=5.0 XT_S_VHI=7.2 \
  bash tools/b1_run.sh "$iterations" "$envs" "$run"
jobs_n=${SLURM_CPUS_PER_TASK:-18}; (( jobs_n > 2 )) && jobs_n=$(( jobs_n - 2 ))
[[ "$run" == c2a ]] && launch+=" && XT_JOBS=$jobs_n bash tools/c2_watch.sh $run"
if [ -n "${XT_FG:-}" ]; then
  echo "Running $run in the foreground (init $init). Log $PWD/$run.log"
  bash -c "$launch"
else
  tmux new-session -d -s claude_c2 -c "$PWD" bash -c "$launch"
  echo "Started $run in claude_c2 (init $init). Log $PWD/$run.log"
fi
