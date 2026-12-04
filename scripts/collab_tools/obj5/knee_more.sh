#!/usr/bin/env bash
# Laptop: extra W35 motor-rule dashes (seeds 4-7) for the passing candidates m36b @6900 and m36a @6900.
cd "/d/inter iit/collab/obj5"
PYV="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
for a in m36b_6900 m36a_6900; do
  mkdir -p pk/$a; [ -f pk/$a/final.pt ] || scp -q -i ~/.ssh/mars_claude mars@10.61.0.192:claude_stab/ckpt/pkg_$a/final.pt pk/$a/; cp pk/m26/deploy.yaml pk/$a/
done
source rt_run.sh
for s in 4 5 6 7; do run subon m36b_6900 35 0 $s & run subon m36a_6900 35 0 $s & wait; done
for a in m36b_6900 m36a_6900; do "$PYV" rt_rules.py $a -- 35 0; done
echo KNEE_MORE_DONE
