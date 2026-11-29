#!/usr/bin/env bash
# Objective D short trial (27 Nov, the team lead "okay lets go"; Codex 142): b1d_1076 learns a1e_919's actions for yaw
# commands at forward commands <= 4.5 m/s; everything else keeps 1076's own actions (weight 4). BC + DAgger, no PPO.
# Env = the one 1076 was trained in (ObjB1c: action delays 0 / 10 / 20 / 30 ms at 20 / 20 / 30 / 30 %).
# Settings are pinned here (no inherited overrides). Runs on Mars. Usage: d4_go.sh [smoke]
set -euo pipefail
case "${1:-}" in
  "")    run=d1a; iterations=15; envs=4096; beta=1.0:5,0.5:10 ;;
  smoke) run=d1smoke; iterations=3; envs=256; beta=1.0:2,0.5:1 ;;
  *)     echo "Usage: $0 [smoke]" >&2; exit 2 ;;
esac
cd "$HOME/claude_stab"
if pgrep -f "$HOME/venvs/dhav/bin/python.*train[.]py[[:space:]]+--task" >/dev/null; then echo "Training already running." >&2; exit 1; fi
if command -v sbatch >/dev/null && [ -z "${SLURM_JOB_ID:-}" ]; then echo "Slurm cluster: submit with tools/slurm_submit.sh, not directly." >&2; exit 1; fi
rm -f "$HOME/GPU"
if tmux has-session -t =claude_d4 2>/dev/null; then echo "tmux session claude_d4 already exists." >&2; exit 1; fi
init="$PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-27_05-51-03_b1d/model_1076.pt"
turn="$PWD/ckpt/pkg_a1e_919_c70/model_jit.pt"
self="$PWD/ckpt/pkg_b1d_1076_c70/model_jit.pt"
for f in "$init" "$turn" "$self"; do [[ -f "$f" ]] || { echo "Missing $f" >&2; exit 1; }; done
py="$HOME/venvs/dhav/bin/python"
for p in patch_objb1 patch_objb1b patch_objb1c patch_objb3 patch_objc1 patch_objc2 patch_objm1 patch_objd1; do "$py" "tools/$p.py" "$PWD"; done
printf -v launch '%q ' env \
  "XT_D_JIT=$turn" "XT_D_SELF_JIT=$self" XT_D_WZ_LO=0.1 XT_D_WZ_HI=0.3 XT_D_VX_FULL=4.5 XT_D_VX_OFF=5.0 XT_D_VY_MAX=0.05 \
  XT_D_WP=4.0 XT_D_WT=1.0 "XT_D_UPDATES=$iterations" XT_D_SAVE=5 \
  "XT_W2A_TEACHER=$init" "XT_W2A_BETA=$beta" XT_W2A_LR=3e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192 \
  XT_B_TASK=ObjD1 XT_B_BCMASK=0 XT_Y_BC=0 "XT_B_INIT=$init" "XT_B_ANCHOR=$init" XT_B_LR=1e-5 \
  XT_B_LAGS=0,2,4,6 XT_B_LAGP=0.2,0.2,0.3,0.3 XT_S_FRAC=0.5 XT_S_VLO=5.0 XT_S_VHI=7.2 \
  bash tools/b1_run.sh "$iterations" "$envs" "$run"
[[ "$run" == d1a ]] && launch+=" && bash tools/d4_watch.sh $run"
tmux new-session -d -s claude_d4 -c "$PWD" bash -c "$launch"
echo "Started $run in claude_d4 (init $init). Log $PWD/$run.log"
