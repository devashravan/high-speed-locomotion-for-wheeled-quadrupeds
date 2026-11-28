#!/usr/bin/env bash
# Mars: ChatGPT round 33 running-stance feasibility. 20d @370 with its four hip raw actions blended toward 0 (default
# hip target) from 3 s after the command, ramped over 1 s; thighs, calves, wheels untouched. Variants (front / rear):
# C 0/0, H25 .25/.25, H50 .5/.5, H75 .75/.75, HR50 0/.5 (H100 1/1 smoke: track 380 / 398 mm but 100 m 23.28 s).
# Per variant: official + 10 noisy 100 m dashes -> stance_gate.py; wheel_spacing.py (track, fore-aft) on the official
# dash; roll / lateral velocity / heading from the timeseries. 4 evaluators.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; O=$H/speed/hipblend; mkdir -p $O
J=$H/ckpt/pkg_arm20d_370_cap6/model_370_jit.pt
run() {
  local out=$1; shift
  [ -f $out/metrics.json ] && return
  ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
      scripts/eval_scenario_dhav1w.py --policy "$J" --name d --out $out --leg-curve measured --no-plot \
      --cmd-vel max 0 0 --distance 100 --heading-hold line --seed 0 "$@" > $out.log 2>&1 ) &
  [ $(jobs -r | wc -l) -ge 4 ] && wait -n
}
declare -A V=( [C]="0 0" [H25]="0.25 0.25" [H50]="0.5 0.5" [H75]="0.75 0.75" [HR50]="0 0.5" )
for v in C H25 H50 H75 HR50; do
  set -- ${V[$v]}
  run $O/${v}_official --hip-blend-front $1 --hip-blend-rear $2
  for ns in 0 1 2 3 4 5 6 7 8 9; do run $O/${v}_noisy_$ns --hip-blend-front $1 --hip-blend-rear $2 --noise-seed $ns --obs-noise 1; done
done
wait
for v in C H25 H50 H75 HR50; do
  echo "== $v (front / rear blend ${V[$v]})"
  $PY $H/tools/stance_gate.py $O/${v}_official $(ls -d $O/${v}_noisy_*/ | sed "s:/$::" | sort -V) 2>/dev/null | head -2 \
    | grep -o -E "^stance [a-z =0-9]+|time [0-9.na]+|cruise [0-9.]+|gap_min [0-9]+|flight [0-9.]+|dip_deg [-0-9.]+" | tr "\n" " "; echo
  $PY $H/tools/wheel_spacing.py $O/${v}_official 2>/dev/null | grep -A4 "running" | grep track | sed "s/^/  /"
  $PY - $O $v <<'EOF'
import glob, json, sys
import numpy as np
o, v = sys.argv[1], sys.argv[2]
ms, rolls, vys = [], [], []
for d in sorted(glob.glob(f"{o}/{v}_*/")):
    try:
        ms.append(json.load(open(d + "metrics.json"))["metrics"])
        z = np.load(d + "timeseries.npz"); t = z["t"]; i0 = int(np.argmax(z["cmd_vx"] > 0.1)); r = t >= t[i0] + 4
        rolls.append(np.degrees(np.abs(z["roll"][r])).max()); vys.append(np.abs(z["vy"][r]).mean())
    except Exception:
        pass
print(f"  runs {len(ms)} falls {sum(bool(m['fell']) for m in ms)} self {sum(bool(m['self_collision']) for m in ms)}  "
      f"max |roll| mean {np.mean(rolls):.1f} deg  mean |vy| {np.mean(vys):.3f} m/s")
EOF
done
echo HIP_DONE
