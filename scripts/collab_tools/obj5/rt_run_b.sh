#!/usr/bin/env bash
# Objective 5 step 1 runner (laptop, Git Bash). run <evaluator: obj4|sub|subon> <arm> <W> <latency ms> <seed> [extra args]
#   obj4  = standing evaluator eval_obj4.py; sub = eval_obj4_sub.py with logging off; subon = logging on (sub.npz,
#   duty.npz, policy input dumped). Output: collab/obj5/rt_runs/<arm>/<mode>_w<W>_l<L>_s<seed><TAG>/
EV="D:/inter iit/rith-eval-local"
PY="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
PK="D:/inter iit/collab/obj5/pk"
OUT="D:/inter iit/collab/obj5/rt_runs"
run() {
  mode=$1; arm=$2; W=$3; L=$4; s=$5; shift 5
  o="$OUT/$arm/${mode}_w${W}_l${L}_s${s}${TAG}"; mkdir -p "$o"
  script=scripts/eval_obj4_sub.py; extra_env=""
  [ "$mode" = obj4 ] && script=scripts/eval_obj4.py
  if [ "$mode" = subon ]; then
    env_on=(XT_EVAL_DUTY=1 "XT_EVAL_SUB=$o/sub.npz" XT_DUMP_OBS=1)
  else
    env_on=()
  fi
  ( cd "$EV" && env PYTHONPATH="$EV" XT_LEG_BRAKE=${BRAKE:-mirror} XT_WHEEL_W=$W CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "${env_on[@]}" \
    "$PY" -W ignore $script --policy "$PK/$arm/final.pt" --deploy-cfg "$PK/$arm/deploy.yaml" \
    --name dash$L --seed $s --noise-seed $s --obs-noise 1 --leg-curve measured --no-plot --out "$o" \
    --cmd-vel 7 0 0 --distance 100 --heading-hold line --latency-ms $L "$@" > "$o/log.txt" 2>&1 )
  echo "done $mode $arm W$W L$L s$s"
}
