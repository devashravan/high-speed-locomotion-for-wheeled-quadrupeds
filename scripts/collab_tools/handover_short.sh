#!/usr/bin/env bash
# Mars: ChatGPT round 27 short-handover sweep. Robust3 drives only the very first part of the launch (before its stepping
# with alternating wheel commands starts at ~0.6 s), then 20d @370. Variants (handover time / fade): S06 0.6/0.2, S08
# 0.8/0.2, S10 1.0/0.3, S12 1.2/0.3. Per variant: official + 10 noisy 100 m dashes (stance_gate.py incl. flat wheel gap)
# and group E noise-free with the same handover (obstacle wheel-centre minimum, wheel_gap.py). 4 evaluators at a time.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; O=$H/speed/handover; mkdir -p $O
J=$H/ckpt/pkg_arm20d_370_cap6/model_370_jit.pt; R=$H/ckpt/rith_robust3/model_1000_jit.pt
run() {
  local out=$1; shift
  [ -f $out/metrics.json ] && return
  ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
      scripts/eval_scenario_dhav1w.py --policy "$J" --name d --out $out --leg-curve measured --no-plot \
      --cmd-vel max 0 0 --distance 100 --heading-hold line --seed 0 "$@" > $out.log 2>&1 ) &
  [ $(jobs -r | wc -l) -ge 4 ] && wait -n
}
declare -A V=( [S06]="--handover-end-s 0.6 --handover-blend-s 0.2" [S08]="--handover-end-s 0.8 --handover-blend-s 0.2"
               [S10]="--handover-end-s 1.0 --handover-blend-s 0.3" [S12]="--handover-end-s 1.2 --handover-blend-s 0.3" )
for v in S06 S08 S10 S12; do
  run $O/${v}_official --handover-policy $R ${V[$v]}
  for ns in 0 1 2 3 4 5 6 7 8 9; do run $O/${v}_noisy_$ns --handover-policy $R ${V[$v]} --noise-seed $ns --obs-noise 1; done
done
wait
for v in S06 S08 S10 S12; do
  XARGS="--handover-policy $R ${V[$v]}" LAW=measured bash $H/tools/deva_sweep.sh ho_${v}_E $J 4 E
done
X=$H/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml
for v in S06 S08 S10 S12; do
  echo "== $v ${V[$v]}"
  $PY $H/tools/stance_gate.py $O/${v}_official $(ls -d $O/${v}_noisy_*/ | sed "s:/$::" | sort -V) 2>/dev/null | head -2 | sed "s/^stance /  /"
  python3 - $O $v <<'EOF'
import glob, json, sys
o, v = sys.argv[1], sys.argv[2]
ms = [json.load(open(f))["metrics"] for f in sorted(glob.glob(f"{o}/{v}_*/metrics.json"))]
print(f"  dash runs {len(ms)}  falls {sum(bool(m['fell']) for m in ms)}  self-contacts {sum(bool(m['self_collision']) for m in ms)}")
EOF
  $PY $H/tools/sweep93.py $H/speed/deva_sweep ho_${v}_E_measured | head -1 | sed "s/^/  E /"
  $PY $H/tools/wheel_gap.py $X $H/speed/deva_sweep/ho_${v}_E_measured/E/* 2>/dev/null \
    | awk '{for(i=1;i<=NF;i++) if($i=="min") m=(m==""||$(i+1)<m)?$(i+1):m} END {print "  E obstacle wheel-centre min (mm, FK) " m}'
done
echo SHORT_DONE
