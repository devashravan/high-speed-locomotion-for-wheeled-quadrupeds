#!/usr/bin/env bash
# Watch m26 in the MuJoCo viewer under the new wheel. Usage: bash view_m26.sh <W> <seed> <dash|blocks>
W=$1; S=$2; C=$3
EV="D:/inter iit/rith-eval-local"; PY="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"; PK="D:/inter iit/collab/obj5/pk/m26"
T=(); [ "$C" = blocks ] && T=(--terrain blocks --terrain-height 0.10)
cd "$EV" && PYTHONPATH="$EV" XT_LEG_BRAKE=mirror XT_WHEEL_W=$W "$PY" -W ignore scripts/eval_obj4.py --policy "$PK/final.pt" --deploy-cfg "$PK/deploy.yaml" \
  --name view_${C}_w${W}_s${S} --seed $S --noise-seed $S --obs-noise 1 --leg-curve measured --out "D:/inter iit/collab/obj5/view_runs/${C}_w${W}_s${S}" \
  --cmd-vel 7 0 0 --distance 100 --heading-hold line --latency-ms 0 "${T[@]}" --viewer 2>&1 | grep -i "result\|self\|fell\|finished\|contact\|peak" | head -12
