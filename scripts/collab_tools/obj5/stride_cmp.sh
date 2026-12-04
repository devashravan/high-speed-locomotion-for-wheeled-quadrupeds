#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
R=rt_runs
python stride_cmp.py $R/m26/subon_w34_l0_s1 $R/x6k3/subon_w34_l0_s1 $R/xw90/subon_w34_l0_s1 $R/xrt10/subon_w34_l0_s1 $R/r10w90t27/subon_w34_l0_s1 $R/m30_6100/subon_w34_l0_s1
python gap_where.py $R/xw90/subon_w34_l0_s1 $R/r10w90t27/subon_w34_l0_s1
