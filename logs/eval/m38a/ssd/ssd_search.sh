#!/bin/bash
# ssd_search.sh LIST_FILE [JOBS]: for each line "name knobs", build pol/<name>.pt (steer.py on m38) and run the 1348-case
# suite (1 seed, offset 0) on it. Results: suite3303/analysis/eval_suite/ssd_<name>/. Times: ssd/times.tsv.
cd ~/rith_wheeltest/ssd; P=~/.conda/envs/dhav/bin/python; M=~/rith_wheeltest/m38; J=${2:-180}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while read -r name knobs; do
  [ -z "$name" ] && continue; [ -f done_$name ] && continue
  mkdir -p pol/$name && cp $M/deploy.yaml pol/$name/deploy.yaml
  $P steer.py $M/final.pt $M/deploy.yaml pol/$name/policy.pt "$knobs" > logs_$name.build 2>&1 || { echo "BUILD FAIL $name"; continue; }
  t0=$(date +%s)
  (cd ~/rith_wheeltest/suite3303 && $P -W ignore scripts/eval_suite_dhav1w.py run --policy ~/rith_wheeltest/ssd/pol/$name/policy.pt \
     --deploy ~/rith_wheeltest/ssd/pol/$name/deploy.yaml --wheel-w 34 --line-all --label ssd_$name --jobs $J) > logs_$name.run 2>&1
  printf "%s\t%s\t%s\t%s\n" "$name" "$knobs" "$(date '+%F %T')" $(( $(date +%s) - t0 )) >> times.tsv
  touch done_$name
done < "$1"
touch DONE_$(basename $1)
