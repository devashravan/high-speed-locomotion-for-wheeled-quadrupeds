#!/usr/bin/env bash
# Mars: distribution gate v2 (ChatGPT round 12 spec, screening level). Training observation noise (--obs-noise 1), measured
# law, eval line hold; same seed sets for every checkpoint (paired comparisons).
#   launch: forward-high 10 kg on flat, settle 1 s and 3 s, commands 5 and 6, noise seeds 0-9           (40 runs)
#   bumps : 6.0 request, 20 m run-up then 10 cm uneven; bare / centred / forward-high 10 kg;
#           terrain seeds 0-4 x noise seeds 100-101 (terrain and noise separated with --noise-seed)       (30 runs)
#   D + E : the team sweep groups D,E with --obs-noise 1 (its 3 seeds)                                    (41 runs)
# Usage: dist_gate.sh <tag> <policy jit (absolute path)> [skipDE]  -> speed/dgate_<tag>/ + dist_sum.py summary
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; O=$H/speed/dgate_$1; J=$2; mkdir -p $O
run() {
  local n=$1; shift
  [ -f $O/$n/metrics.json ] && return
  ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
      scripts/eval_scenario_dhav1w.py --policy "$J" --name f --out $O/$n --leg-curve measured --heading-hold line --no-plot \
      --obs-noise 1 "$@" > $O/$n.log 2>&1 ) &
  [ $(jobs -r | wc -l) -ge 5 ] && wait -n
}
for ns in 0 1 2 3 4 5 6 7 8 9; do
  for st in 1.0 3.0; do
    for c in 5 6; do
      run launch_st${st}_c${c}_s$ns --cmd-vel $c 0 0 --distance 20 --settle-s $st --payload-kg 10 --com-shift 0.07 0 0.14 \
          --seed 0 --noise-seed $ns
    done
  done
done
for ts in 0 1 2 3 4; do
  for ns in 100 101; do
    R="--cmd-vel 6 0 0 --distance 60 --runup 20 --terrain uneven --terrain-height 0.10 --seed $ts --noise-seed $ns"
    run bumps_bare_t${ts}_s$ns $R
    run bumps_payC_t${ts}_s$ns $R --payload-kg 10 --com-shift 0 0 0.14
    run bumps_payF_t${ts}_s$ns $R --payload-kg 10 --com-shift 0.07 0 0.14
  done
done
wait
$PY $H/tools/dist_sum.py $O
if [ "${3:-}" != "skipDE" ]; then
  LAW=measured XARGS="--obs-noise 1" bash $H/tools/deva_sweep.sh dgate_$1_DEnoisy "$J" 5 D,E
  $PY $H/tools/sweep93.py $H/speed/deva_sweep dgate_$1_DEnoisy_measured | head -1 | sed "s/^/dist DEnoisy /"
fi
