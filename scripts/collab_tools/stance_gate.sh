#!/usr/bin/env bash
# Mars: arm 20a speed + stance gate for one policy (ChatGPT round 16). Official 100 m dash (noise-free, default 1 s stand)
# + 10 noisy dashes (obs-noise 1, noise seeds 0-9), summarised by stance_gate.py; then group E (noise-free) with the obstacle
# wheel-centre minimum (wheel_gap.py). Usage: stance_gate.sh <tag> <policy jit (absolute)>  -> speed/sgate_<tag>/
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; O=$H/speed/sgate_$1; J=$2; mkdir -p $O
run() {
  local n=$1; shift
  [ -f $O/$n/metrics.json ] && return
  ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
      scripts/eval_scenario_dhav1w.py --policy "$J" --name d --out $O/$n --leg-curve measured --no-plot \
      --cmd-vel max 0 0 --distance 100 --heading-hold line "$@" > $O/$n.log 2>&1 ) &
  [ $(jobs -r | wc -l) -ge 4 ] && wait -n
}
run dash_official --seed 0
for ns in 0 1 2 3 4 5 6 7 8 9; do run dash_noisy_$ns --seed 0 --noise-seed $ns --obs-noise 1; done
wait
$PY $H/tools/stance_gate.py $O/dash_official $(ls -d $O/dash_noisy_*/ | sed "s:/$::" | sort -V) | sed "s/^stance /stance s1 /"
run dash3_official --seed 0 --settle-s 3.0
for ns in 0 1 2 3 4 5 6 7 8 9; do run dash3_noisy_$ns --seed 0 --noise-seed $ns --obs-noise 1 --settle-s 3.0; done
wait
$PY $H/tools/stance_gate.py $O/dash3_official $(ls -d $O/dash3_noisy_*/ | sed "s:/$::" | sort -V) | sed "s/^stance /stance s3 /"
LAW=measured bash $H/tools/deva_sweep.sh sgate_$1_E "$J" 4 E
$PY $H/tools/sweep93.py $H/speed/deva_sweep sgate_$1_E_measured | head -1 | sed "s/^/stance E /"
$PY $H/tools/wheel_gap.py $H/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml $H/speed/deva_sweep/sgate_$1_E_measured/E/* \
  | awk '{for(i=1;i<=NF;i++) if($i=="min") m=(m==""||$(i+1)<m)?$(i+1):m} END {print "stance E obstacle wheel-centre min (mm, FK) " m}'
