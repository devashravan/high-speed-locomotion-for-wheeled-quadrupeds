#!/usr/bin/env bash
# Laptop (5 Dec): "Pi ~6 ms + rare missed ticks" on m36b at command C: run_one C LAT P SEED [extra args]
cd "/d/inter iit/rith-eval-hw"
PY="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
PK="D:/inter iit/collab/obj5/pk/m36b_6997"
run_one() {
  C=$1; L=$2; P=$3; S=$4; shift 4
  o="D:/inter iit/collab/obj5/rt_runs/hwtick/c${C}_l${L}_p${P}_s${S}${TAG}"; mkdir -p "$o"
  env PYTHONPATH="D:/inter iit/rith-eval-hw;D:/inter iit/rith-eval-local" XT_LEG_BRAKE=mirror XT_WHEEL_W=34 \
    XT_TICKMISS_P=$P XT_TICKMISS_SEED=$S CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 \
    "$PY" -W ignore scripts/eval_obj4.py --policy "$PK/final.pt" --deploy-cfg "$PK/deploy.yaml" --name tick \
    --seed $S --noise-seed $S --obs-noise 1 --leg-curve measured --no-plot --out "$o" \
    --cmd-vel $C 0 0 --distance 100 --heading-hold line --latency-ms $L "$@" > "$o/log.txt" 2>&1
  echo "done c$C l$L p$P s$S: $(grep -h -o 'end_reason[^,]*\|fell[^,]*' "$o"/*/metrics.json 2>/dev/null | head -2 | tr '\n' ' ')"
}
