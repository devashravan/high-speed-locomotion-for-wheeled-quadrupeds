#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c1p1 | tail -1); ~/venvs/dhav/bin/python tools/c1_tb_series.py $R Curriculum/c1_bars_case/c0/episodes Curriculum/c1_bars_case/c0/success_rate Curriculum/c1_bars_case/c0/end_x_m Curriculum/c1_bars_case/cFL/episodes Curriculum/c1_bars_case/cFL/success_rate Curriculum/c1_bars_case/cFL/end_x_m Curriculum/c1_bars_case/cFL/fell_frac Curriculum/c1_bars_case/cFL/calfhip_frac 2>&1' > c1p_series.txt 2>&1
cat c1p_series.txt
