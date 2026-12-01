#!/usr/bin/env bash
# Objective D2 (27 Nov, the team lead "Build it and keep running"; Codex 144 / 145 / 146): PPO fine-tune with the D cohort,
# the D rewards and command-gated holds (see tools/patch_objd2.py). Env = B1c (delays 0 / 10 / 20 / 30 ms).
# 10 critic warm-up updates (actor frozen) + the rest actor updates, std frozen, checkpoints every 10; the hold target
# is ALWAYS b1d_1076 (and a1e_919 on gentle turns), whatever checkpoint the run starts from.
# Every setting of a run is one of the variables below (defaults = run d2a) and is written to <run>.settings.
# L1 (1 Dec): copy of d5_go.sh for the launch run L1 (tools/patch_objl1.py, task ObjL1); XT_L1_* variables pass through.
# Runs on Mars. Usage: [XT_D2_RUN=d2b XT_D2_...=...] d5_go.sh [smoke]
set -euo pipefail
cd "$HOME/claude_stab"
L=$PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed
anchor="${XT_D2_ANCHOR:-$L/2026-11-27_05-51-03_b1d/model_1076.pt}"
run=${XT_D2_RUN:-d2a}; iterations=${XT_D2_ITERS:-100}; envs=4096
init=${XT_D2_INIT:-$anchor}
lr=${XT_D2_LR:-1e-5}; sfrac=${XT_D2_SFRAC:-0.4}
frac=${XT_D2_FRAC:-0.8}; frough=${XT_D2_FRAC_ROUGH:-0.0}; mix=${XT_D2_MIX:-0.15,0.15,0.10,0.20,0.25,0.15}
w_track=${XT_D2_W_TRACK:-1.0}; w_over=${XT_D2_W_OVER:-2.0}; w_yaw=${XT_D2_W_YAW:-1.0}; w_calf=${XT_D2_W_CALF:-1.0}
w_tuckx=${XT_D2_W_TUCKX:-0.5}; w_trackw=${XT_D2_W_TRACKW:-0.35}; w_lin=${XT_D2_W_LIN:-0.0}; owide=${XT_D2_OVER_WIDE:-0}
wturn=${XT_D2_WTURN:-0.1}
# any further XT_D2_* variable of the caller (XT_D2_CALF_M, XT_D2_X_BACK, XT_D2_BAND, XT_D2_BAND_TURNS, XT_D2_TURN_VX,
# ...) is passed to the training process as it is and recorded in <run>.settings
known=" XT_D2_RUN XT_D2_ITERS XT_D2_INIT XT_D2_LR XT_D2_SFRAC XT_D2_FRAC XT_D2_FRAC_ROUGH XT_D2_MIX XT_D2_W_TRACK XT_D2_W_OVER XT_D2_W_YAW XT_D2_W_CALF XT_D2_W_TUCKX XT_D2_W_TRACKW XT_D2_W_LIN XT_D2_OVER_WIDE XT_D2_WTURN XT_D2_WSPRINT XT_D2_ANCHOR "
extra=()
while IFS= read -r name; do
  [[ "$name" == XT_D2_* && "$known" != *" $name "* ]] && extra+=( "$name=${!name}" )
  [[ "$name" == XT_M2_* || "$name" == XT_L1_* ]] && extra+=( "$name=${!name}" )          # m2a switches (tools/patch_objd2.py), recorded too
done < <(compgen -e)
case "${1:-}" in
  "")    ;;
  smoke) run=l1smoke; iterations=13; envs=256 ;;
  *)     echo "Usage: $0 [smoke]" >&2; exit 2 ;;
esac
if pgrep -f "$HOME/venvs/dhav/bin/python.*train[.]py[[:space:]]+--task" >/dev/null; then echo "Training already running." >&2; exit 1; fi
if command -v sbatch >/dev/null && [ -z "${SLURM_JOB_ID:-}" ]; then echo "Slurm cluster: submit with tools/slurm_submit.sh, not directly." >&2; exit 1; fi
rm -f "$HOME/GPU"
# XT_FG=1 (29 Nov) = run in the foreground, no tmux: inside a Slurm job the training must stay in the job's own
# process tree (a tmux server may live outside the job's GPU allocation).
if [ -z "${XT_FG:-}" ] && tmux has-session -t =claude_d5 2>/dev/null; then echo "tmux session claude_d5 already exists." >&2; exit 1; fi
if ls -d "$L"/*_"$run" >/dev/null 2>&1 && [ "$run" != l1smoke ]; then echo "a run named $run already exists: pick another XT_D2_RUN" >&2; exit 1; fi
turn="$PWD/ckpt/pkg_a1e_919_c70/model_jit.pt"
for f in "$init" "$anchor" "$turn"; do [[ -f "$f" ]] || { echo "Missing $f" >&2; exit 1; }; done
py="$HOME/venvs/dhav/bin/python"
for p in patch_objb1 patch_objb1b patch_objb1c patch_objb3 patch_objc1 patch_objc2 patch_objm1 patch_objd1 patch_objd2 patch_objl1; do "$py" "tools/$p.py" "$PWD"; done
# XT_D2_LAM (29 Nov, run s3b) = weight of the copy (BC) term against PPO; 100 in every run up to s3a
echo "run $run lambda ${XT_D2_LAM:-100} init $init anchor $anchor iterations $iterations envs $envs lr $lr s_frac $sfrac d_frac $frac d_frac_rough $frough mix $mix weights track $w_track over $w_over yaw $w_yaw calf $w_calf tuckx $w_tuckx trackw $w_trackw lin $w_lin over_wide $owide turn_hold $wturn sprint_hold ${XT_D2_WSPRINT:-1.0} rest_hold ${XT_D2_WREST:-0.01} contact_term_all_tiles ${XT_B_TERM_ALL:-0} extra ${extra[*]:-none} $(date)" | tee "$run.settings"
printf -v launch '%q ' env \
  ${extra[@]+"${extra[@]}"} \
  "XT_D2_TURN_JIT=$turn" XT_D2_WSTAND=1.0 "XT_D2_WSPRINT=${XT_D2_WSPRINT:-1.0}" "XT_D2_WTURN=$wturn" "XT_D2_WREST=${XT_D2_WREST:-0.01}" "XT_B_TERM_ALL=${XT_B_TERM_ALL:-0}" \
  "XT_D2_FRAC=$frac" "XT_D2_FRAC_ROUGH=$frough" "XT_D2_MIX=$mix" \
  "XT_D2_W_TRACK=$w_track" "XT_D2_W_OVER=$w_over" "XT_D2_W_YAW=$w_yaw" "XT_D2_W_CALF=$w_calf" \
  "XT_D2_W_TUCKX=$w_tuckx" "XT_D2_W_TRACKW=$w_trackw" "XT_D2_W_LIN=$w_lin" "XT_D2_OVER_WIDE=$owide" \
  "XT_D2_UPDATES=$iterations" XT_D2_SAVE=10 \
  "XT_DISABLE_ANCHOR1=${XT_D2_NOANCHOR1:-0}" XT_B_TASK=ObjL1 XT_B_BCMASK=0 "XT_Y_BC=${XT_D2_LAM:-100}" "XT_B_INIT=$init" "XT_B_ANCHOR=$anchor" "XT_B_LR=$lr" XT_B_FAIL=100 \
  XT_B_LAGS=0,2,4,6 XT_B_LAGP=0.2,0.2,0.3,0.3 "XT_S_FRAC=$sfrac" XT_S_VLO=5.0 XT_S_VHI=7.2 \
  bash tools/b1_run.sh "$iterations" "$envs" "$run"
[[ "$run" != l1smoke && "${XT_D2_NOWATCH:-0}" != 1 ]] && launch+=" && bash tools/d5_watch.sh dash $run"
if [ -n "${XT_FG:-}" ]; then
  echo "Running $run in the foreground. Log $PWD/$run.log"
  bash -c "$launch"
else
  tmux new-session -d -s claude_d5 -c "$PWD" bash -c "$launch"
  echo "Started $run in claude_d5. Log $PWD/$run.log"
fi
