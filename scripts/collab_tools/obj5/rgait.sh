#!/usr/bin/env bash
# Laptop: does the rough bias make the teacher STRIDE on 10 cm blocks? rt3r15 / rt3r25, W34, cmd 7, seeds 2 / 4.
cd "/d/inter iit/collab/obj5"
source rt_run.sh
TAG=_blk
run subon rt3r15 34 0 2 --terrain blocks --terrain-height 0.10 & run subon rt3r25 34 0 2 --terrain blocks --terrain-height 0.10 & wait
run subon rt3r15 34 0 4 --terrain blocks --terrain-height 0.10 & run subon rt3r25 34 0 4 --terrain blocks --terrain-height 0.10 & wait
sed -i 's/for arm in ("robust3", "m35_6500"):/for arm in ("robust3", "m35_6500", "rt3r15", "rt3r25"):/' gait_compare.py
"/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" gait_compare.py
echo RGAIT_DONE
