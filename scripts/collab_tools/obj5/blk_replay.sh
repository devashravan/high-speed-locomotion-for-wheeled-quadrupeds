#!/usr/bin/env bash
# Laptop: replay failing m36a @6900 blocks10 seeds (self-contacts) with logging, then print the contact pairs.
cd "/d/inter iit/collab/obj5"
mkdir -p pk/m36a_6900
[ -f pk/m36a_6900/final.pt ] || scp -q -i ~/.ssh/mars_claude mars@10.61.0.192:claude_stab/ckpt/pkg_m36a_6900/final.pt pk/m36a_6900/
cp pk/m26/deploy.yaml pk/m36a_6900/
source rt_run.sh
TAG=_blk
run subon m36a_6900 34 0 15 --terrain blocks --terrain-height 0.10 & run subon m36a_6900 34 0 27 --terrain blocks --terrain-height 0.10 & wait
run subon m36a_6900 33 0 25 --terrain blocks --terrain-height 0.10 & run subon m36a_6900 35 0 6 --terrain blocks --terrain-height 0.10 & wait
"/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" sc_pairs.py "rt_runs/m36a_6900/subon_w3*_blk"
echo REPLAY_DONE
