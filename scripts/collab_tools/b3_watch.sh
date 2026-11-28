#!/usr/bin/env bash
# B3 checkpoint tests: per saved jit (every 2nd + last), cap 7, 3 seeds (terrain + noise seed s):
#   flat 0 ms (peak), flat 30 ms, uneven 6 cm 0 / 20 ms, bars 10 cm 0 / 20 ms; no push.  -> speed/b3_<run>.txt
RN=$1
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; RITH=$H/rith; OUT=$H/speed/b3_$RN.txt; cd $H
: > $OUT
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN | tail -1)
ALL=$(ls $R/model_*_jit.pt | sort -V); LAST=$(echo "$ALL" | tail -1)
n=0; LABS=""
for J in $(echo "$ALL" | awk 'NR%2==1'; echo $LAST); do
  M=$(basename $J | sed -n "s/^model_\([0-9]*\)_jit\.pt$/\1/p"); L=${RN}_$M
  case " $LABS " in *" $L "*) continue;; esac
  P=$C/pkg_${L}_c70; mkdir -p $P; cp $J $P/model_jit.pt; rm -rf $P/params; cp -r $C/pkg_ys3_c70/params $P/
  LABS="$LABS $L"
  for V in "flat_l0|" "flat_l30|--latency-ms 30" "unev_l0|--terrain uneven --terrain-height 0.06" \
           "unev_l20|--terrain uneven --terrain-height 0.06 --latency-ms 20" "bars_l0|--terrain bars --terrain-height 0.10" \
           "bars_l20|--terrain bars --terrain-height 0.10 --latency-ms 20"; do
    tag=${V%%|*}; args=${V#*|}
    for s in 0 1 2; do
      O=speed/b3_ft/${L}_${tag}_s$s; rm -rf $O
      ( cd $RITH && PYTHONPATH=$RITH MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 $PY scripts/eval_scenario_dhav1w.py \
          --policy $P/model_jit.pt --name p --leg-curve measured --no-plot --seed $s --noise-seed $s --obs-noise 1 \
          --heading-hold line --cmd-vel max 0 0 --distance 100 $args --out $H/$O > /dev/null 2>&1 ) &
      n=$((n+1)); [ $((n % 10)) -eq 0 ] && wait
    done
  done
done
wait
$PY - $LABS >> $OUT <<'EOF'
import glob, json, sys
import numpy as np
print("label       case      | ok  fall self | peak mean min | held | 100 m")
for L in sys.argv[1:]:
    for tag in ("flat_l0", "flat_l30", "unev_l0", "unev_l20", "bars_l0", "bars_l20"):
        r = []
        for p in sorted(glob.glob(f"speed/b3_ft/{L}_{tag}_s*")):
            try:
                r.append(json.load(open(f"{p}/metrics.json"))["metrics"])
            except Exception:
                pass
        if not r:
            continue
        ok = sum((not m.get("fell")) and not m.get("self_collision") and m.get("end_reason") in ("distance", "duration") for m in r)
        pk = [m["vx_peak"] for m in r]; hd = [m["vx_held"] for m in r]
        tm = [m["dash_time_s"] for m in r if m.get("dash_time_s")]
        print(f"{L:11s} {tag:9s} | {ok}/{len(r)} {sum(bool(m.get('fell')) for m in r):4d} {sum(bool(m.get('self_collision')) for m in r):4d} | "
              f"{np.mean(pk):5.3f} {np.min(pk):5.3f} | {np.mean(hd):4.2f} | {np.mean(tm) if tm else float('nan'):5.2f}")
EOF
echo "B3_WATCH_DONE $(date +%H:%M)" >> $OUT
