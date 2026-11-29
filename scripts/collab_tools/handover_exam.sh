#!/usr/bin/env bash
# Mars: ChatGPT round 25 launch-handover test. Main policy (default 20d @370) stands 1 s and cruises; teammate A's Robust3 drives
# the launch from command onset, fading out over 0.5 s to the handover time. Variants: C control (no handover), H1 1.5 s,
# H2 2.0 s, H3 2.5 s, H4 2.0 s legs only. Per variant: official 100 m dash + 10 noisy (obs-noise 1, noise seeds 0-9),
# measured law; summary = stance_gate.py (dip, launch thigh, t3 / t4, time, cruise, flight, gaps) + falls / self-contacts.
# Usage: handover_exam.sh [main jit]  -> speed/handover/<variant>_{official,noisy_N}
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; O=$H/speed/handover; mkdir -p $O
J=${1:-$H/ckpt/pkg_arm20d_370_cap6/model_370_jit.pt}; R=$H/ckpt/rith_robust3/model_1000_jit.pt
run() {
  local out=$1; shift
  [ -f $out/metrics.json ] && return
  ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
      scripts/eval_scenario_dhav1w.py --policy "$J" --name d --out $out --leg-curve measured --no-plot \
      --cmd-vel max 0 0 --distance 100 --heading-hold line --seed 0 "$@" > $out.log 2>&1 ) &
  [ $(jobs -r | wc -l) -ge 5 ] && wait -n
}
declare -A V=( [C]="" [H1]="--handover-policy $R --handover-end-s 1.5" [H2]="--handover-policy $R --handover-end-s 2.0"
               [H3]="--handover-policy $R --handover-end-s 2.5" [H4]="--handover-policy $R --handover-end-s 2.0 --handover-legs-only" )
for v in C H1 H2 H3 H4; do
  run $O/${v}_official ${V[$v]}
  for ns in 0 1 2 3 4 5 6 7 8 9; do run $O/${v}_noisy_$ns ${V[$v]} --noise-seed $ns --obs-noise 1; done
done
wait
for v in C H1 H2 H3 H4; do
  echo "== $v ${V[$v]##*/}"
  $PY $H/tools/stance_gate.py $O/${v}_official $(ls -d $O/${v}_noisy_*/ | sed "s:/$::" | sort -V) 2>/dev/null | head -2 \
    | sed "s/^stance /  /"
  python3 - $O $v <<'EOF'
import glob, json, sys
o, v = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(f"{o}/{v}_*/metrics.json")):
    m = json.load(open(f))["metrics"]
    rows.append((f.split("/")[-2], bool(m["fell"]), bool(m["self_collision"]), round(m.get("distance_m", 0), 1)))
bad = [r for r in rows if r[1] or r[2]]
print(f"  runs {len(rows)}  falls {sum(r[1] for r in rows)}  self-contacts {sum(r[2] for r in rows)}  " + " ".join(f"{r[0]}:{'F' if r[1] else ''}{'S' if r[2] else ''}@{r[3]}" for r in bad))
EOF
done
echo HANDOVER_DONE
