#!/usr/bin/env bash
# Plan M short trial (27 Nov, the team lead "Run the trial"; Codex 138): b1d_1076 student, BC + DAgger only, no PPO.
#   labels: unloaded -> frozen 1076; loaded (>= 5 kg, straight command) -> teammate B 8800 with its forward command capped
#   at 3.0 in every history frame; first 10 ticks of every episode = 1076, ramp to teammate B by tick 25; loss 2 : 1.
#   exposure: flat 36 %, bars 20 %, obstacles / rough 15 % each, uneven 14 %; on bars / uneven 60 % loaded with 10 kg at
#   the 9 PS positions (equal weights); flat launch payloads as in the parent; rough dashes U(1, 7), 30 % exactly 7.0;
#   delays = the parent's mix (0 / 10 / 20 / 30 ms at 20 / 20 / 30 / 30 %).
# Runs on Mars from any directory. Usage: m1_go.sh [smoke]
set -euo pipefail
case "${1:-}" in
  "")    run=m1a; iterations=15; envs=4096 ;;        # Codex 139: agreed settings pinned, no inherited overrides
  smoke) run=m1smoke; iterations=3; envs=256 ;;
  *)     echo "Usage: $0 [smoke]" >&2; exit 2 ;;
esac
cd "$HOME/claude_stab"
if pgrep -f "$HOME/venvs/dhav/bin/python.*train[.]py[[:space:]]+--task" >/dev/null; then echo "Training already running." >&2; exit 1; fi
if command -v sbatch >/dev/null && [ -z "${SLURM_JOB_ID:-}" ]; then echo "Slurm cluster: submit with tools/slurm_submit.sh, not directly." >&2; exit 1; fi
rm -f "$HOME/GPU"
if tmux has-session -t =claude_m1 2>/dev/null; then echo "tmux session claude_m1 already exists." >&2; exit 1; fi
init="$PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-27_05-51-03_b1d/model_1076.pt"
arp="$PWD/ckpt/pkg_arpit_c4/model_jit.pt"
[[ -f "$init" ]] || { echo "Missing $init" >&2; exit 1; }
[[ -f "$arp" ]] || { echo "Missing $arp" >&2; exit 1; }
py="$HOME/venvs/dhav/bin/python"
for p in patch_objb1 patch_objb1b patch_objb1c patch_objb3 patch_objc1 patch_objc2 patch_objm1; do "$py" "tools/$p.py" "$PWD"; done
beta=1.0:5,0.5:10
[[ "$run" == m1smoke ]] && beta=1.0:2,0.5:1
printf -v launch '%q ' env \
  XT_C1_OBSTACLES_SHARE=0.15 XT_C1_FLAT_SHARE=0.36 XT_C1_RANDOM_ROUGH_SHARE=0.15 XT_C1_UNEVEN_SHARE=0.14 XT_C1_BARS_SHARE=0.20 \
  XT_C1_HARD_FRAC=0.5 XT_C1_HARD_ROWS=17,18 XT_C1_LOAD_FRAC=0.6 XT_C1_CASE_WEIGHTS=1,1,1,1,1,1,1,1,1 XT_C1_TOP_FRAC=0.3 \
  XT_C1_PAYLOAD_KG=10.0 XT_C1_DASH_LO=1.0 XT_C1_DASH_HI=7.0 XT_C1_W_SUPPORT=0 XT_C1_W_MARGIN=0 \
  XT_C1_BAR_LOW_M=0.02 XT_C1_BAR_HIGH_M=0.10 XT_C1_BAR_TOP_M=0.12 XT_C1_BAR_RISE_ROW=17 XT_C1_BAR_TOP_ROW=19 \
  "XT_M_JIT=$arp" XT_M_CAP=3.0 XT_M_WARM=10 XT_M_RAMP=25 XT_M_WU=2.0 XT_M_WL=1.0 XT_M_KG=5.0 "XT_M_UPDATES=$iterations" XT_M_SAVE=5 \
  "XT_W2A_TEACHER=$init" "XT_W2A_BETA=$beta" XT_W2A_LR=3e-5 XT_W2A_EPOCHS=3 XT_W2A_MB=8192 \
  XT_B_TERM_ALL=1 XT_B_TASK=ObjM1 XT_B_BCMASK=0 XT_Y_BC=0 "XT_B_INIT=$init" "XT_B_ANCHOR=$init" XT_B_LR=1e-5 XT_B_FAIL=100 \
  XT_B_LAGS=0,2,4,6 XT_B_LAGP=0.2,0.2,0.3,0.3 XT_S_FRAC=0.5 XT_S_VLO=5.0 XT_S_VHI=7.2 \
  bash tools/b1_run.sh "$iterations" "$envs" "$run"
[[ "$run" == m1a ]] && launch+=" && XT_JOBS=16 bash tools/m1_watch.sh $run"
tmux new-session -d -s claude_m1 -c "$PWD" bash -c "$launch"
echo "Started $run in claude_m1 (init $init). Log $PWD/$run.log"
