#!/usr/bin/env bash
# Run on Mars from any directory. Usage: bash tools/c1_go.sh [smoke]
set -euo pipefail

case "${1:-}" in
  "")    run=c1;      iterations=${XT_C1_UPDATES:-50}; envs=${XT_C1_ENVS:-4096} ;;
  smoke) run=c1smoke; iterations=${XT_C1_SMOKE_UPDATES:-2}; envs=${XT_C1_SMOKE_ENVS:-256} ;;
  probe|probesmoke|trialA|trialB|trialsmoke)
    # Probe P1 (the team lead 27 Nov "Run the probe"; Codex 129): ONLY loaded bars - 10 kg c0 / cFL half each, rows 17-18
    # (10 cm), 0 ms, command exactly 7.0; no BC hold (no unloaded flat samples). Disposable, not a candidate.
    export XT_C1_OBSTACLES_SHARE=0.001 XT_C1_FLAT_SHARE=0.001 XT_C1_RANDOM_ROUGH_SHARE=0.001 XT_C1_UNEVEN_SHARE=0.001
    export XT_C1_BARS_SHARE=0.996 XT_C1_HARD_FRAC=1.0 XT_C1_HARD_ROWS=17,18 XT_C1_LOAD_FRAC=1.0
    export XT_C1_CASE_WEIGHTS=1,0,0,0,0,1,0,0,0 XT_C1_TOP_FRAC=1.0 XT_C1_SAVE_INTERVAL=20
    export XT_C1_LAGS=0 XT_C1_LAG_WEIGHTS=1.0 XT_C1_BC_WEIGHT=0
    # Codex 130: pin everything the comparison depends on (no inherited overrides)
    export XT_C1_CHECKPOINT=1076 XT_C1_PAYLOAD_KG=10.0 XT_C1_DASH_LO=1.0 XT_C1_DASH_HI=7.0 XT_C1_CRITIC_UPDATES=10
    export XT_C1_BAR_LOW_M=0.02 XT_C1_BAR_HIGH_M=0.10 XT_C1_BAR_TOP_M=0.12 XT_C1_BAR_RISE_ROW=17 XT_C1_BAR_TOP_ROW=19
    export XT_C1_LR=1e-5 XT_C1_CONTACT_COST=100
    export XT_C1_W_SUPPORT=0 XT_C1_W_MARGIN=0 XT_C1_INIT_RUN=b1d
    # Corner trials (the team lead 27 Nov "Run both trials"; Codex 131 / 132): the probe setup, from probe c1p1 @1185,
    # A = RR-support cost only, B = FL joint-stop margin cost only, both on cFL episodes only
    case "$1" in
      trialA|trialB|trialsmoke)
        export XT_C1_INIT_RUN=c1p1 XT_C1_CHECKPOINT=1185 XT_C1_SUPPORT_TARGET=0.30 XT_C1_SUPPORT_FORCE_N=15.0
        export XT_C1_MARGIN_RAD=0.15 XT_C1_HIP_STOP=0.838 XT_C1_KNEE_FOLD_STOP=-2.800 ;;
    esac
    case "$1" in
      probe)      run=c1p1;      iterations=110; envs=4096 ;;
      probesmoke) run=c1p1smoke; iterations=2;   envs=256 ;;
      # Codex 133: start small; both capped at 5 % of the ~5 tracking reward (A max cost 1, B max cost 2)
      trialA)     run=c1ta; iterations=110; envs=4096; export XT_C1_W_SUPPORT=0.25 ;;
      trialB)     run=c1tb; iterations=110; envs=4096; export XT_C1_W_MARGIN=0.125 ;;
      trialsmoke) run=c1tsmoke; iterations=2; envs=256; export XT_C1_W_SUPPORT=0.25 XT_C1_W_MARGIN=0.125 ;;
    esac
    export XT_C1_UPDATES=$iterations ;;
  *)     echo "Usage: $0 [smoke|probe|probesmoke|trialA|trialB|trialsmoke]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  echo "Usage: $0 [smoke]" >&2
  exit 2
fi

cd "$HOME/claude_stab"
guard_training() {
  # only OUR environment's training (on a shared machine other users run train.py too)
  if pgrep -f "$HOME/venvs/dhav/bin/python.*train[.]py[[:space:]]+--task" >/dev/null; then
    echo "Training already running. C1 did not start." >&2
    exit 1
  fi
}
guard_training
if tmux has-session -t =claude_c1 2>/dev/null; then
  echo "tmux session claude_c1 already exists." >&2
  exit 1
fi

checkpoint=${XT_C1_CHECKPOINT:-1076}
shopt -s nullglob
init_run=${XT_C1_INIT_RUN:-b1d}
candidates=( "$PWD"/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_"$init_run"/"model_${checkpoint}.pt" )
if (( ${#candidates[@]} == 0 )); then
  echo "Missing *_${init_run}/model_${checkpoint}.pt" >&2
  exit 1
fi
init=${candidates[${#candidates[@]}-1]}
[[ -f "$init" ]] || { echo "Missing $init" >&2; exit 1; }
py="$HOME/venvs/dhav/bin/python"
for patch in patch_objb1 patch_objb1b patch_objb1c patch_objb3 patch_objc1; do
  "$py" "tools/$patch.py" "$PWD"
done

# Embed the calling environment's XT_C1_* values even when a tmux server is already running.
c1_overrides=()
while IFS= read -r name; do
  [[ "$name" == XT_C1_* ]] && c1_overrides+=( "$name=${!name}" )
done < <(compgen -e)
printf -v launch '%q ' env "${c1_overrides[@]}" \
  XT_B_TERM_ALL=1 XT_B_TASK=ObjC1 XT_B_BCMASK=1 \
  "XT_B_BC_LAGMAX=${XT_C1_BC_LAG:-0}" "XT_Y_BC=${XT_C1_BC_WEIGHT:-100}" \
  "XT_B_INIT=$init" "XT_B_ANCHOR=$init" "XT_B_LR=${XT_C1_LR:-1e-5}" \
  "XT_B_FAIL=${XT_C1_CONTACT_COST:-100}" \
  "XT_B_LAGS=${XT_C1_LAGS:-0,2,4,6}" "XT_B_LAGP=${XT_C1_LAG_WEIGHTS:-0.2,0.2,0.3,0.3}" \
  "XT_S_FRAC=${XT_S_FRAC:-0.5}" "XT_S_VLO=${XT_S_VLO:-5.0}" "XT_S_VHI=${XT_S_VHI:-7.2}" \
  bash tools/b1_run.sh "$iterations" "$envs" "$run"
if [[ "$run" == c1p1 || "$run" == c1ta || "$run" == c1tb ]]; then
  launch+=" && bash tools/c1p_watch.sh $run"
elif [[ "$run" == c1 ]]; then
  launch+=' && bash tools/c1_watch.sh c1'
fi

guard_training
tmux new-session -d -s claude_c1 -c "$PWD" bash -c "$launch"
echo "Started $run in claude_c1. Training log is $PWD/$run.log."
