#!/usr/bin/env bash
# Laptop (Codex 256 diagnostic): does the stride survive a flat-to-blocks transition? 30 m flat then 70 m of 10 cm blocks,
# command 7, W34, seeds 1 / 2, m35 @6698 and rt3q10. Then speed on the block section from the physics logs.
cd "/d/inter iit/collab/obj5"
source rt_run.sh
TAG=_fb
T="--terrain flat flat flat blocks blocks blocks blocks blocks blocks blocks --terrain-height 0.10"
run subon m35_6698 34 0 1 $T & run subon m35_6698 34 0 2 $T & wait
run subon rt3q10 34 0 1 $T & run subon rt3q10 34 0 2 $T & wait
"/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" fb_speed.py
echo FB_DONE
