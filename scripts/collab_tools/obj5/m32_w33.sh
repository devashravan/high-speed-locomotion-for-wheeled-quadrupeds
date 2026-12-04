#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
R=rt_runs
python gap_where.py $R/m32_6100/subon_w33_l0_s1 $R/rt03/subon_w33_l0_s1
python stride_cmp.py $R/m32_6100/subon_w33_l0_s1 $R/rt03/subon_w33_l0_s1
