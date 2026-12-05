#!/bin/bash
# 93-case sweep (vel-est-split-arch) x 30 seeds x m36b / m38 / m38a: one run per case per seed (--seeds 1, then --seed k
# appended to every run, which overrides the case's own seed). 3 seeds at a time per model, 27 jobs each.
cd ~/rith_wheeltest/velsweep/repo; export PY=~/.conda/envs/dhav/bin/python OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
H=~/rith_wheeltest; O=$H/velsweep/s30; mkdir -p $O
one() { local m=$1 k=$2 pol=$3 dep=$4
  bash scripts/eval_scenario_dhav1w.sh $pol --seeds 1 --jobs 27 --out $O/$m/k$k -- --deploy-cfg $dep --seed $k > $O/${m}_k$k.log 2>&1; }
export -f one; export O
for spec in "m36b $H/m36b/model_6997_jit.pt $H/m36b/deploy.yaml" "m38 $H/m38/final.pt $H/m38/deploy.yaml" \
            "m38a $H/m38a/pkg/final.pt $H/m38a/pkg/deploy.yaml"; do
  set -- $spec
  (seq 0 29 | xargs -P 3 -I{} bash -c "one $1 {} $2 $3"; touch $O/$1.done) &
done
wait; touch $O/ALL_DONE
