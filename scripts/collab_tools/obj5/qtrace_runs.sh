#!/usr/bin/env bash
# Laptop: severity traces at command 7, W34, seed 1: m34 @6399 and m26 on uneven 2 / 4 cm (60 m), then the Q audit
# (q_trace.py) on these and on the blocks / flat dash logs already on disk.
cd "/d/inter iit/collab/obj5"
source rt_run.sh
export TAG=_un2
run subon m34_6399 34 0 1 --terrain uneven --terrain-height 0.02 --distance 60 & run subon m26 34 0 1 --terrain uneven --terrain-height 0.02 --distance 60 & wait
export TAG=_un4
run subon m34_6399 34 0 1 --terrain uneven --terrain-height 0.04 --distance 60 & run subon m26 34 0 1 --terrain uneven --terrain-height 0.04 --distance 60 & wait
R=rt_runs
"/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe" -W ignore q_trace.py \
  $R/m34_6399/subon_w34_l0_s1 $R/m34_6399/subon_w34_l0_s1_un2 $R/m34_6399/subon_w34_l0_s1_un4 $R/m34_6399/subon_w34_l0_s3_blk \
  $R/m26/subon_w34_l0_s1 $R/m26/subon_w34_l0_s1_un2 $R/m26/subon_w34_l0_s1_un4 $R/m26/subon_w34_l0_s5_blk
echo QTRACE_DONE
